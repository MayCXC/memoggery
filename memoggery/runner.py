"""2D episode runner, harness comparison, lattice frontier, and sweep decay estimation."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional, Sequence

from .causal_work import (
    canonical_tokenize,
    compare_capability_inputs,
    effective_window,
    is_strict_subtype,
    strictly_pareto_dominates,
)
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

    Exogenous coordinate ``delta_tok_exo`` counts episode turn prompt tokens only, while
    harness-generated tokens and calls are tracked on ``work``.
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
                    session_exo_tokens = 0
                    for turn in sess.turns:
                        proxy.set_coordinates(session_idx=sess.session_idx, turn_idx=turn.turn_idx)
                        session_exo_tokens += len(canonical_tokenize(turn.prompt))
                        reply = harness.send_turn(turn.prompt)
                        responses.append(reply)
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
                            delta_tau = (session_exo_tokens / w) if w > 0 else 0.0
                            checkpoints.append(
                                CheckpointOutcome(
                                    checkpoint_id=turn.checkpoint_id,
                                    session_idx=sess.session_idx,
                                    turn_idx=turn.turn_idx,
                                    passed=ver.passed,
                                    score=ver.score,
                                    delta_s=delta_s,
                                    delta_tau=delta_tau,
                                    delta_tok_exo=session_exo_tokens,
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
    """True iff ``candidate`` memogs ``baseline`` on identical ``episode_id``.

    ``Spec(X) <= Spec(Y)`` and ``score(X) >= score(Y)`` with at least one strict,
    where ``Spec(H) = (model_mask(H), W_eff(H), off_wire(H))`` and ``W_eff(0) = +inf``.
    """
    if candidate.episode_id != baseline.episode_id:
        raise ValueError(
            f"Comparison requires identical episode_id: {candidate.episode_id!r} != {baseline.episode_id!r}"
        )
    _verify_wire_model_mask(candidate)
    _verify_wire_model_mask(baseline)
    cap_le, cap_lt = compare_capability_inputs(
        mask_x=candidate.mask_set,
        window_x=candidate.window_ceiling_tokens,
        off_wire_x=candidate.off_wire_compute,
        mask_y=baseline.mask_set,
        window_y=baseline.window_ceiling_tokens,
        off_wire_y=baseline.off_wire_compute,
    )
    return is_strict_subtype(
        in_le=cap_le,
        in_lt=cap_lt,
        out_x=candidate.score,
        out_y=baseline.score,
    )


def best_score_for_mask(
    trials: Sequence[TrialResult],
    mask: Iterable[str],
    *,
    max_window: int = 0,
) -> Optional[TrialResult]:
    """Return the winning trial runnable inside environment ``(mask, max_window)``."""
    if not trials:
        return None
    ep_id = trials[0].episode_id
    target_mask = frozenset(mask)
    target_w = effective_window(max_window)
    eligible: list[TrialResult] = []
    for t in trials:
        if t.episode_id != ep_id:
            raise ValueError("All trials in a lattice query must share identical episode_id")
        _verify_wire_model_mask(t)
        if t.mask_set <= target_mask and effective_window(t.window_ceiling_tokens) <= target_w:
            eligible.append(t)
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda t: (t.score, -len(t.mask_set), -effective_window(t.window_ceiling_tokens), t.harness_id),
    )


def lattice_frontier(trials: Sequence[TrialResult]) -> tuple[TrialResult, ...]:
    """Return all unmogged trials on the same ``episode_id``."""
    if not trials:
        return ()
    ep_id = trials[0].episode_id
    for t in trials:
        if t.episode_id != ep_id:
            raise ValueError("All trials in lattice_frontier must share identical episode_id")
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
) -> ComparisonResult:
    """Compare harness ``candidate`` (X) against ``baseline`` (Y) on identical ``episode_id``."""
    if candidate.episode_id != baseline.episode_id:
        raise ValueError(
            f"Comparison requires identical episode_id: {candidate.episode_id!r} != {baseline.episode_id!r}"
        )

    _verify_wire_model_mask(candidate)
    _verify_wire_model_mask(baseline)
    if stateless is not None:
        if stateless.episode_id != baseline.episode_id:
            raise ValueError("stateless trial must match episode_id")
        _verify_wire_model_mask(stateless)

    x_s = candidate.score
    y_s = baseline.score
    st_s = stateless.score if stateless is not None else None
    diff = x_s - y_s

    x_cap_le_y, x_cap_lt_y = compare_capability_inputs(
        mask_x=candidate.mask_set,
        window_x=candidate.window_ceiling_tokens,
        off_wire_x=candidate.off_wire_compute,
        mask_y=baseline.mask_set,
        window_y=baseline.window_ceiling_tokens,
        off_wire_y=baseline.off_wire_compute,
    )
    y_cap_le_x, y_cap_lt_x = compare_capability_inputs(
        mask_x=baseline.mask_set,
        window_x=baseline.window_ceiling_tokens,
        off_wire_x=baseline.off_wire_compute,
        mask_y=candidate.mask_set,
        window_y=candidate.window_ceiling_tokens,
        off_wire_y=candidate.off_wire_compute,
    )
    x_mog_y = is_strict_subtype(in_le=x_cap_le_y, in_lt=x_cap_lt_y, out_x=x_s, out_y=y_s)
    y_mog_x = is_strict_subtype(in_le=y_cap_le_x, in_lt=y_cap_lt_x, out_x=y_s, out_y=x_s)

    if x_mog_y:
        verdict = "candidate_memogs"
    elif y_mog_x:
        verdict = "baseline_memogs"
    elif x_cap_le_y and y_cap_le_x and diff == 0.0:
        verdict = "tie"
    else:
        verdict = "incomparable"

    mem_lift: Optional[float] = None
    if stateless is not None and st_s is not None:
        cand_le_st, _ = compare_capability_inputs(
            mask_x=candidate.mask_set,
            window_x=candidate.window_ceiling_tokens,
            off_wire_x=candidate.off_wire_compute,
            mask_y=stateless.mask_set,
            window_y=stateless.window_ceiling_tokens,
            off_wire_y=stateless.off_wire_compute,
        )
        if cand_le_st:
            mem_lift = x_s - st_s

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
        candidate_window=candidate.window_ceiling_tokens,
        baseline_window=baseline.window_ceiling_tokens,
        candidate_off_wire=candidate.off_wire_compute,
        baseline_off_wire=baseline.off_wire_compute,
    )

    return ComparisonResult(
        candidate_id=candidate.harness_id,
        baseline_id=baseline.harness_id,
        candidate_mask=candidate.model_mask,
        baseline_mask=baseline.model_mask,
        candidate_window=candidate.window_ceiling_tokens,
        baseline_window=baseline.window_ceiling_tokens,
        episode_id=baseline.episode_id,
        workload=baseline.workload,
        candidate_score=x_s,
        baseline_score=y_s,
        stateless_score=st_s,
        score_diff=diff,
        candidate_cap_le_baseline=x_cap_le_y,
        baseline_cap_le_candidate=y_cap_le_x,
        candidate_memogs_baseline=x_mog_y,
        baseline_memogs_candidate=y_mog_x,
        verdict=verdict,
        memory_lift=mem_lift,
        by_model_ratios=by_model_ratios,
        strict_pareto_dominates=pareto,
        off_wire_unaccounted=off_wire_unaccounted,
    )


def estimate_decay_surface(
    *,
    harness_id: str,
    checkpoints: Sequence[CheckpointOutcome],
    tolerance: float = 0.05,
) -> DecaySurface:
    """Fit identifiable terms of ``score(u, v) = b0 + b1*u + b2*v + b3*u*v`` over a multi-point sweep.

    Uses exact full-rank normal equations (zero ridge regularization): only basis terms whose
    design submatrix is full rank are fitted; unidentified slopes/interactions return ``None``.
    """
    if not checkpoints:
        return DecaySurface(
            harness_id=harness_id,
            n_points=0,
            score_origin=None,
            slope_delta_s=None,
            slope_delta_tau=None,
            interaction_curvature=None,
            capacity_s_star=None,
            capacity_tau_star=None,
            tolerance=tolerance,
        )

    pts = [
        (
            math.log2(1.0 + max(0.0, float(cp.delta_s))),
            math.log2(1.0 + max(0.0, float(cp.delta_tau))),
            float(cp.score),
        )
        for cp in checkpoints
    ]
    distinct_u = len({round(u, 12) for u, _, _ in pts})
    distinct_v = len({round(v, 12) for _, v, _ in pts})
    distinct_uv = len({(round(u, 12), round(v, 12)) for u, v, _ in pts})

    # Choose the maximal identifiable model hierarchy: full bilinear -> additive -> 1D -> constant.
    candidates_cols: list[tuple[int, ...]] = []
    if distinct_u >= 2 and distinct_v >= 2 and distinct_uv >= 4:
        candidates_cols.append((0, 1, 2, 3))
    if distinct_u >= 2 and distinct_v >= 2 and distinct_uv >= 3:
        candidates_cols.append((0, 1, 2))
    if distinct_u >= 2:
        candidates_cols.append((0, 1))
    if distinct_v >= 2:
        candidates_cols.append((0, 2))
    candidates_cols.append((0,))

    fitted: dict[int, float] = {}
    for cols in candidates_cols:
        k = len(cols)
        xtx = [[0.0] * k for _ in range(k)]
        xty = [0.0] * k
        for u, v, y in pts:
            full = (1.0, u, v, u * v)
            phi = [full[c] for c in cols]
            for i in range(k):
                xty[i] += phi[i] * y
                for j in range(k):
                    xtx[i][j] += phi[i] * phi[j]
        sol = _solve_full_rank(xtx, xty)
        if sol is not None:
            fitted = {c: sol[i] for i, c in enumerate(cols)}
            break

    within_s = [cp.delta_s for cp in checkpoints if cp.loss <= tolerance + 1e-12]
    within_tau = [cp.delta_tau for cp in checkpoints if cp.loss <= tolerance + 1e-12]
    return DecaySurface(
        harness_id=harness_id,
        n_points=len(checkpoints),
        score_origin=fitted.get(0),
        slope_delta_s=fitted.get(1),
        slope_delta_tau=fitted.get(2),
        interaction_curvature=fitted.get(3),
        capacity_s_star=max(within_s) if within_s else None,
        capacity_tau_star=max(within_tau) if within_tau else None,
        tolerance=tolerance,
    )


def _solve_full_rank(a: list[list[float]], b: list[float]) -> Optional[list[float]]:
    """Exact Gaussian elimination with partial pivoting; returns ``None`` if singular."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            return None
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
