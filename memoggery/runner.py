"""2D episode runner, Boolean model-mask lattice comparison, and score-decay estimation."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional, Sequence

from .causal_work import project_regimes, strictly_pareto_dominates
from .harness import Harness
from .proxy import LocalUpstreamHandler, WireMeteringProxy
from .types import (
    CheckpointOutcome,
    ComparisonResult,
    DecaySurface,
    TrialResult,
)
from .workload import Workload


def dyadic_schedule(max_value: int) -> tuple[int, ...]:
    """Return ``(0, 1, 2, 4, ..., <= max_value)`` for logarithmic scale sweeps."""
    if max_value < 0:
        return ()
    out = [0]
    k = 1
    while k <= max_value:
        out.append(k)
        k *= 2
    if out[-1] != max_value and max_value > 0:
        out.append(max_value)
    return tuple(out)


def run_trial(
    *,
    harness: Harness,
    workload: Workload,
    upstream_url: Optional[str] = None,
    local_handler: Optional[LocalUpstreamHandler] = None,
    enforce_mask: bool = True,
    off_wire_compute: Optional[Mapping[str, Any]] = None,
) -> TrialResult:
    """Execute one 2D ``X[0..S-1][0..T_s-1]`` episode through ``WireMeteringProxy``.

    When ``enforce_mask`` is True (default), ``WireMeteringProxy`` enforces ``harness.model_mask``
    on the wire so calls to models outside the harness's mask receive HTTP ``403 model_not_in_mask``.
    """
    ep = workload.episode
    workspace_dir = workload.prepare_workspace()
    checkpoints: list[CheckpointOutcome] = []
    responses: list[str] = []
    declared_mask = tuple(sorted(harness.model_mask))

    try:
        with WireMeteringProxy(
            window_ceiling_tokens=ep.window_ceiling_tokens,
            upstream_url=upstream_url,
            local_handler=local_handler,
            allowed_models=harness.model_mask if (enforce_mask and harness.model_mask) else None,
        ) as proxy:
            harness.start_episode(
                workspace_dir=workspace_dir,
                proxy_base_url=proxy.base_url,
                window_ceiling_tokens=ep.window_ceiling_tokens,
            )
            try:
                for sess in ep.sessions:
                    harness.reset_session(sess.session_id)
                    session_gen_tokens = 0
                    for turn in sess.turns:
                        proxy.set_coordinates(session_idx=sess.session_idx, turn_idx=turn.turn_idx)
                        before_calls = len(proxy.records())
                        reply = harness.send_turn(turn.prompt)
                        responses.append(reply)
                        turn_calls = proxy.records()[before_calls:]
                        session_gen_tokens += sum(
                            c.tree_churn_tokens + c.output_tokens
                            for c in turn_calls
                            if not c.rejected and c.lane != "embed"
                        )
                        if turn.checkpoint_id is not None:
                            ver = workload.verify_checkpoint(
                                checkpoint_id=turn.checkpoint_id,
                                workspace_dir=workspace_dir,
                                last_response=reply,
                            )
                            dep_s = (
                                turn.dependency_session_idx
                                if turn.dependency_session_idx is not None
                                else sess.session_idx
                            )
                            delta_s = max(0, sess.session_idx - dep_s)
                            w = ep.window_ceiling_tokens
                            delta_tau = (session_gen_tokens / w) if w > 0 else float(session_gen_tokens)
                            checkpoints.append(
                                CheckpointOutcome(
                                    checkpoint_id=turn.checkpoint_id,
                                    session_idx=sess.session_idx,
                                    turn_idx=turn.turn_idx,
                                    passed=ver.passed,
                                    score=ver.score,
                                    delta_s=delta_s,
                                    delta_tau=delta_tau,
                                    detail=ver.detail,
                                )
                            )
            finally:
                harness.finish_episode()
            calls = proxy.records()
            work = proxy.causal_work()
    finally:
        workload.cleanup_workspace(workspace_dir)

    final_mask = declared_mask if declared_mask else tuple(sorted(work.models()))
    return TrialResult(
        harness_id=harness.harness_id,
        model_mask=final_mask,
        episode_id=ep.episode_id,
        workload=ep.workload,
        window_ceiling_tokens=ep.window_ceiling_tokens,
        checkpoints=tuple(checkpoints),
        calls=calls,
        work=work,
        responses=tuple(responses),
        off_wire_compute=dict(off_wire_compute or {}),
    )


def _verify_wire_model_mask(trial: TrialResult) -> None:
    """Verify every accepted wire call used a model contained in ``trial.model_mask``."""
    mask = trial.mask_set
    outside = sorted(
        {
            c.model_id
            for c in trial.calls
            if not c.rejected and c.model_id and c.model_id not in mask
        }
    )
    if outside:
        raise ValueError(
            f"Trial {trial.harness_id!r} declared model_mask={list(trial.model_mask)!r} "
            f"but accepted wire calls used models outside mask: {outside!r}"
        )


def memogs(candidate: TrialResult, baseline: TrialResult) -> bool:
    """True iff ``candidate`` memogs ``baseline`` on identical ``(episode_id, W)``.

    Exact improper-subset lattice rule:
      ``mask(X) <= mask(Y)`` AND ``score(X) > score(Y)`` AND no unmatched off-wire compute in ``X``.
    """
    if candidate.episode_id != baseline.episode_id:
        raise ValueError(
            f"Comparison requires identical episode_id: {candidate.episode_id!r} != {baseline.episode_id!r}"
        )
    if candidate.window_ceiling_tokens != baseline.window_ceiling_tokens:
        raise ValueError(
            "Comparison requires identical window_ceiling_tokens: "
            f"{candidate.window_ceiling_tokens} != {baseline.window_ceiling_tokens}"
        )
    _verify_wire_model_mask(candidate)
    _verify_wire_model_mask(baseline)
    if candidate.off_wire_compute and candidate.off_wire_compute != baseline.off_wire_compute:
        return False
    return (candidate.mask_set <= baseline.mask_set) and (candidate.score > baseline.score)


def best_score_for_mask(
    trials: Sequence[TrialResult],
    mask: Iterable[str],
) -> Optional[TrialResult]:
    """Return the highest-scoring trial whose ``model_mask`` is an improper subset of ``mask``.

    Distributes every trial's score upward across all superset masks ``T >= mask(trial)`` on the
    Boolean lattice ``(2^U, <=)``. Requires all trials to share ``(episode_id, W)``.
    """
    if not trials:
        return None
    ep_id = trials[0].episode_id
    w = trials[0].window_ceiling_tokens
    target = frozenset(mask)
    eligible: list[TrialResult] = []
    for t in trials:
        if t.episode_id != ep_id or t.window_ceiling_tokens != w:
            raise ValueError("All trials in a lattice query must share identical (episode_id, W)")
        _verify_wire_model_mask(t)
        if t.mask_set <= target:
            eligible.append(t)
    if not eligible:
        return None
    # Highest score; tie-break by smaller model mask cardinality, then deterministic ID
    return max(eligible, key=lambda t: (t.score, -len(t.mask_set), t.harness_id))


def lattice_frontier(trials: Sequence[TrialResult]) -> tuple[TrialResult, ...]:
    """Return all unmogged trials (maximal elements under the improper-subset memog partial order)."""
    if not trials:
        return ()
    ep_id = trials[0].episode_id
    w = trials[0].window_ceiling_tokens
    for t in trials:
        if t.episode_id != ep_id or t.window_ceiling_tokens != w:
            raise ValueError("All trials in lattice_frontier must share identical (episode_id, W)")
        _verify_wire_model_mask(t)
    out: list[TrialResult] = []
    for i, t in enumerate(trials):
        dominated = any(
            (j != i) and memogs(other, t)
            for j, other in enumerate(trials)
        )
        if not dominated:
            out.append(t)
    return tuple(out)


def compare_harnesses(
    *,
    candidate: TrialResult,
    baseline: TrialResult,
    stateless: Optional[TrialResult] = None,
    lam: float = 0.1,
    model_scales: Optional[Mapping[str, float]] = None,
) -> ComparisonResult:
    """Compare harness ``candidate`` (X) against ``baseline`` (Y) on identical ``(episode_id, W)``.

    Evaluates the exact improper-subset lattice relation:
      - ``candidate_memogs_baseline`` iff ``mask(X) <= mask(Y)`` and ``score(X) > score(Y)``
        (with no unmatched off-wire compute in ``X``)
      - ``baseline_memogs_candidate`` iff ``mask(Y) <= mask(X)`` and ``score(Y) > score(X)``
        (with no unmatched off-wire compute in ``Y``)
      - ``tie`` iff ``mask(X) == mask(Y)`` and ``score(X) == score(Y)``
      - ``incomparable`` otherwise (disjoint masks, or higher score obtained with models outside
        the other harness's mask)
    """
    if candidate.episode_id != baseline.episode_id:
        raise ValueError(
            f"Comparison requires identical episode_id: {candidate.episode_id!r} != {baseline.episode_id!r}"
        )
    if candidate.window_ceiling_tokens != baseline.window_ceiling_tokens:
        raise ValueError(
            "Comparison requires identical window_ceiling_tokens: "
            f"{candidate.window_ceiling_tokens} != {baseline.window_ceiling_tokens}"
        )

    _verify_wire_model_mask(candidate)
    _verify_wire_model_mask(baseline)
    if stateless is not None:
        if stateless.episode_id != baseline.episode_id or stateless.window_ceiling_tokens != baseline.window_ceiling_tokens:
            raise ValueError("stateless trial must match (episode_id, window_ceiling_tokens)")
        _verify_wire_model_mask(stateless)

    x_s = candidate.score
    y_s = baseline.score
    st_s = stateless.score if stateless is not None else None
    diff = x_s - y_s

    x_sub_y = candidate.mask_set <= baseline.mask_set
    y_sub_x = baseline.mask_set <= candidate.mask_set
    x_mog_y = memogs(candidate, baseline)
    y_mog_x = memogs(baseline, candidate)

    if x_mog_y:
        verdict = "candidate_memogs"
    elif y_mog_x:
        verdict = "baseline_memogs"
    elif candidate.mask_set == baseline.mask_set and diff == 0.0:
        verdict = "tie"
    else:
        verdict = "incomparable"

    def _ratio(num: int, den: int) -> float:
        if den == 0:
            return 1.0 if num == 0 else math.inf
        return num / den

    all_models = sorted(
        candidate.work.models() | baseline.work.models() | candidate.mask_set | baseline.mask_set
    )
    by_model_ratios: dict[str, dict[str, float]] = {}
    for m in all_models:
        xm = candidate.work.work_for(m)
        ym = baseline.work.work_for(m)
        by_model_ratios[m] = {
            "V_read": _ratio(xm.v_read, ym.v_read),
            "V_churn": _ratio(xm.v_churn, ym.v_churn),
            "V_gen": _ratio(xm.v_gen, ym.v_gen),
            "M": _ratio(xm.call_count, ym.call_count),
        }

    off_wire_unaccounted = bool(candidate.off_wire_compute or baseline.off_wire_compute)
    pareto = strictly_pareto_dominates(
        x_s,
        y_s,
        candidate.work,
        baseline.work,
        candidate_mask=candidate.mask_set,
        baseline_mask=baseline.mask_set,
        candidate_off_wire=candidate.off_wire_compute,
        baseline_off_wire=baseline.off_wire_compute,
    )
    regimes = project_regimes(
        candidate_score=x_s,
        baseline_score=y_s,
        candidate_work=candidate.work,
        baseline_work=baseline.work,
        lam=lam,
        model_scales=model_scales,
        off_wire_unaccounted=off_wire_unaccounted,
    )

    return ComparisonResult(
        candidate_id=candidate.harness_id,
        baseline_id=baseline.harness_id,
        candidate_mask=candidate.model_mask,
        baseline_mask=baseline.model_mask,
        episode_id=baseline.episode_id,
        workload=baseline.workload,
        window_ceiling_tokens=baseline.window_ceiling_tokens,
        candidate_score=x_s,
        baseline_score=y_s,
        stateless_score=st_s,
        score_diff=diff,
        candidate_subset_of_baseline=x_sub_y,
        baseline_subset_of_candidate=y_sub_x,
        candidate_memogs_baseline=x_mog_y,
        baseline_memogs_candidate=y_mog_x,
        verdict=verdict,
        memory_lift=(x_s - st_s) if (st_s is not None and stateless is not None and stateless.mask_set <= candidate.mask_set) else None,
        by_model_ratios=by_model_ratios,
        strict_pareto_dominates=pareto,
        regimes=regimes,
        off_wire_unaccounted=off_wire_unaccounted,
    )


def estimate_decay_surface(
    *,
    harness_id: str,
    checkpoints: Sequence[CheckpointOutcome],
    tolerance: float = 0.05,
    ridge: float = 1e-9,
) -> DecaySurface:
    """Fit ``score(u, v) = b0 + b1*u + b2*v + b3*u*v`` over ``u = log2(1 + Delta_s)``, ``v = log2(1 + Delta_tau)``."""
    if not checkpoints:
        return DecaySurface(
            harness_id=harness_id,
            score_origin=0.0,
            slope_delta_s=0.0,
            slope_delta_tau=0.0,
            interaction_curvature=0.0,
            capacity_s_star=None,
            capacity_tau_star=None,
            tolerance=tolerance,
        )

    xtx = [[0.0] * 4 for _ in range(4)]
    xty = [0.0] * 4
    for cp in checkpoints:
        u = math.log2(1.0 + max(0.0, float(cp.delta_s)))
        v = math.log2(1.0 + max(0.0, float(cp.delta_tau)))
        phi = (1.0, u, v, u * v)
        y = cp.score
        for i in range(4):
            xty[i] += phi[i] * y
            for j in range(4):
                xtx[i][j] += phi[i] * phi[j]
    for i in (1, 2, 3):
        xtx[i][i] += ridge

    beta = _solve_linear_system(xtx, xty)

    within_s = [cp.delta_s for cp in checkpoints if cp.loss <= tolerance + 1e-12]
    within_tau = [cp.delta_tau for cp in checkpoints if cp.loss <= tolerance + 1e-12]
    return DecaySurface(
        harness_id=harness_id,
        score_origin=beta[0],
        slope_delta_s=beta[1],
        slope_delta_tau=beta[2],
        interaction_curvature=beta[3],
        capacity_s_star=max(within_s) if within_s else None,
        capacity_tau_star=max(within_tau) if within_tau else None,
        tolerance=tolerance,
    )


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-15:
            continue
        mat[col], mat[pivot] = mat[pivot], mat[col]
        div = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            for j in range(col, n + 1):
                mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]
