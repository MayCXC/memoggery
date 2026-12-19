"""CLI entrypoint for ``memog``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .causal_work import effective_window
from .harness import HermesHarness
from .proxy import WireMeteringProxy
from .runner import compare_harnesses, estimate_decay_surface, lattice_frontier, run_trial
from .types import CallRecord, CausalWork, CheckpointOutcome, ModelWork, TrialResult
from .workload import build_ledger_repo_chain


def trial_to_dict(trial: TrialResult) -> dict[str, Any]:
    return dataclasses.asdict(trial)


def trial_from_dict(data: dict[str, Any]) -> TrialResult:
    raw_work = dict(data["work"])
    by_model_raw = raw_work.get("by_model") or {}
    by_model: dict[str, ModelWork] = {}
    for k, v in by_model_raw.items():
        mv = dict(v)
        mv["lanes"] = tuple(mv.get("lanes") or ())
        by_model[str(k)] = ModelWork(**mv)
    raw_work["by_model"] = by_model
    raw_mask = data.get("model_mask") or ()
    return TrialResult(
        harness_id=str(data["harness_id"]),
        model_mask=tuple(sorted(str(m) for m in raw_mask)),
        episode_id=str(data["episode_id"]),
        workload=str(data["workload"]),
        window_ceiling_tokens=int(data["window_ceiling_tokens"]),
        checkpoints=tuple(CheckpointOutcome(**c) for c in data.get("checkpoints", ())),
        calls=tuple(CallRecord(**c) for c in data.get("calls", ())),
        work=CausalWork(**raw_work),
        responses=tuple(data.get("responses", ())),
        off_wire_compute=dict(data.get("off_wire_compute") or {}),
    )


def _parse_model_scales(items: Sequence[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Expected MODEL=SCALE for --model-scale, got {item!r}")
        model_id, raw_val = item.split("=", 1)
        out[model_id.strip()] = float(raw_val.strip())
    return out


def _fmt_mask(mask: Sequence[str]) -> str:
    return "{" + ", ".join(mask) + "}"


def _fmt_w(w: int) -> str:
    return "inf" if int(w) <= 0 else str(int(w))


def format_comparison_text(
    *,
    candidate: TrialResult,
    baseline: TrialResult,
    stateless: TrialResult | None = None,
    lam: float = 0.1,
    model_scales: Mapping[str, float] | None = None,
) -> str:
    cmp = compare_harnesses(
        candidate=candidate,
        baseline=baseline,
        stateless=stateless,
        lam=lam,
        model_scales=model_scales,
    )
    s_cand = estimate_decay_surface(harness_id=candidate.harness_id, checkpoints=candidate.checkpoints)
    s_base = estimate_decay_surface(harness_id=baseline.harness_id, checkpoints=baseline.checkpoints)

    if cmp.verdict == "candidate_memogs":
        verdict = f"{cmp.candidate_id} memogs {cmp.baseline_id} ({cmp.score_diff:+.4f})"
    elif cmp.verdict == "baseline_memogs":
        verdict = f"{cmp.baseline_id} memogs {cmp.candidate_id} ({-cmp.score_diff:+.4f})"
    elif cmp.verdict == "tie":
        verdict = f"tie between {cmp.candidate_id} and {cmp.baseline_id} (+0.0000)"
    else:
        verdict = (
            f"incomparable ({cmp.candidate_id} mask={_fmt_mask(cmp.candidate_mask)} W={_fmt_w(cmp.candidate_window)} "
            f"vs {cmp.baseline_id} mask={_fmt_mask(cmp.baseline_mask)} W={_fmt_w(cmp.baseline_window)}, "
            f"diff={cmp.score_diff:+.4f})"
        )

    lines = [
        f"memog | episode={cmp.episode_id}",
        f"  result: {verdict} | pareto={cmp.strict_pareto_dominates}",
        f"  {cmp.candidate_id:<18} score={cmp.candidate_score:.4f}  mask={_fmt_mask(cmp.candidate_mask)}  W={_fmt_w(cmp.candidate_window)}",
        f"  {cmp.baseline_id:<18} score={cmp.baseline_score:.4f}  mask={_fmt_mask(cmp.baseline_mask)}  W={_fmt_w(cmp.baseline_window)}",
    ]
    if cmp.stateless_score is not None:
        lift_str = f"  memory_lift={cmp.memory_lift:+.4f}" if cmp.memory_lift is not None else "  memory_lift=uncomparable"
        lines.append(f"  {'stateless':<18} score={cmp.stateless_score:.4f}{lift_str}")
    if cmp.off_wire_unaccounted:
        lines.append("  off-wire compute declared: scalarized regime ratios withheld")

    lines.append("  wire work by model (X vs Y):")
    for m, ratios in cmp.by_model_ratios.items():
        xm = candidate.work.work_for(m)
        ym = baseline.work.work_for(m)
        ratio_str = "  ".join(f"{k}={v:.3f}x" for k, v in ratios.items())
        lines.append(
            f"    {m}: X=(read={xm.v_read}, churn={xm.v_churn}, gen={xm.v_gen}, M={xm.call_count}, reuse={xm.prefix_reuse_ratio:.3f}) "
            f"vs Y=(read={ym.v_read}, churn={ym.v_churn}, gen={ym.v_gen}, M={ym.call_count}, reuse={ym.prefix_reuse_ratio:.3f}) | {ratio_str}"
        )

    lines.append(f"  regimes (lambda={lam}):")
    for reg in cmp.regimes:
        if reg.ratio is None or reg.net_gain is None:
            why = (
                f"uncalibrated_models={list(reg.uncalibrated_models)}"
                if reg.uncalibrated_models
                else "off_wire_compute_declared"
            )
            lines.append(f"    {reg.regime:<12} uncalibrated ({why})")
        else:
            lines.append(
                f"    {reg.regime:<12} work_ratio={reg.ratio:.3f}x  net_gain={reg.net_gain:+.4f}"
            )
    lines.append(
        f"  decay ({s_cand.harness_id}): s0={s_cand.score_origin:.3f}  dS/dlog2(1+Ds)={s_cand.slope_delta_s:+.4f}  dS/dlog2(1+Dtau)={s_cand.slope_delta_tau:+.4f}  s*={s_cand.capacity_s_star}"
    )
    lines.append(
        f"  decay ({s_base.harness_id}): s0={s_base.score_origin:.3f}  dS/dlog2(1+Ds)={s_base.slope_delta_s:+.4f}  dS/dlog2(1+Dtau)={s_base.slope_delta_tau:+.4f}  s*={s_base.capacity_s_star}"
    )
    return "\n".join(lines)


def _cmd_proxy(args: argparse.Namespace) -> int:
    allowed = set(args.allow_model) if args.allow_model else None
    proxy = WireMeteringProxy(
        window_ceiling_tokens=args.window,
        upstream_url=args.upstream,
        allowed_models=allowed,
    )
    proxy.start()
    print(f"memog proxy listening at {proxy.base_url} -> {args.upstream} (W={_fmt_w(args.window)})", flush=True)
    stop = False

    def _sig(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)
    try:
        while not stop:
            time.sleep(0.25)
    finally:
        work = proxy.causal_work()
        proxy.stop()
        if args.out:
            Path(args.out).write_text(json.dumps(dataclasses.asdict(work), indent=2) + "\n", encoding="utf-8")
        print(json.dumps(dataclasses.asdict(work), indent=2), flush=True)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    cand = trial_from_dict(json.loads(Path(args.candidate).read_text(encoding="utf-8")))
    base = trial_from_dict(json.loads(Path(args.baseline).read_text(encoding="utf-8")))
    stateless = (
        trial_from_dict(json.loads(Path(args.stateless).read_text(encoding="utf-8")))
        if args.stateless
        else None
    )
    scales = _parse_model_scales(args.model_scale)
    print(
        format_comparison_text(
            candidate=cand,
            baseline=base,
            stateless=stateless,
            lam=args.lam,
            model_scales=scales,
        )
    )
    return 0


def _cmd_frontier(args: argparse.Namespace) -> int:
    trials = [trial_from_dict(json.loads(Path(p).read_text(encoding="utf-8"))) for p in args.trials]
    front = lattice_frontier(trials)
    print(f"memog frontier ({len(front)}/{len(trials)} unmogged):")
    for t in sorted(front, key=lambda r: (len(r.model_mask), effective_window(r.window_ceiling_tokens), -r.score, r.harness_id)):
        print(f"  {t.harness_id:<20} score={t.score:.4f}  mask={_fmt_mask(t.model_mask)}  W={_fmt_w(t.window_ceiling_tokens)}")
    return 0


def _cmd_run_hermes_pair(args: argparse.Namespace) -> int:
    workload = build_ledger_repo_chain(
        window_ceiling_tokens=args.window,
        distractor_sessions=args.distractors,
    )
    baseline = HermesHarness(
        harness_id=args.baseline_id,
        model_id=args.model,
        extra_models=args.baseline_extra_model or (),
        hermes_bin=args.hermes_bin,
        provider=args.provider,
    )
    candidate = HermesHarness(
        harness_id=args.candidate_id,
        model_id=args.model,
        extra_models=args.candidate_extra_model or (),
        hermes_bin=args.hermes_bin,
        provider=args.provider,
        memory_provider=args.memory_provider,
        context_engine=args.context_engine,
        plugin_dirs=tuple(Path(p) for p in (args.plugin_dir or ())),
    )
    base_res = run_trial(harness=baseline, workload=workload, upstream_url=args.upstream)
    cand_res = run_trial(harness=candidate, workload=workload, upstream_url=args.upstream)

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "baseline.json").write_text(json.dumps(trial_to_dict(base_res), indent=2) + "\n", encoding="utf-8")
        (out_dir / "candidate.json").write_text(json.dumps(trial_to_dict(cand_res), indent=2) + "\n", encoding="utf-8")

    scales = _parse_model_scales(args.model_scale)
    print(format_comparison_text(candidate=cand_res, baseline=base_res, lam=args.lam, model_scales=scales))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="memog", description="Function-variance evaluation and comparison of memory harnesses")
    sub = p.add_subparsers(dest="command", required=True)

    sp_proxy = sub.add_parser("proxy", help="Run local wire-metering, model-mask, and window-ceiling proxy")
    sp_proxy.add_argument("--upstream", required=True, help="Upstream inference API base URL")
    sp_proxy.add_argument("--window", type=int, default=8192, help="Enforced active context ceiling W (0 = unbounded)")
    sp_proxy.add_argument("--allow-model", action="append", default=[], help="Model ID permitted in model mask")
    sp_proxy.add_argument("--out", default=None, help="Optional JSON path for CausalWork summary on exit")
    sp_proxy.set_defaults(func=_cmd_proxy)

    sp_cmp = sub.add_parser("compare", help="Compare two saved trial JSON files under (M, W) -> score variance")
    sp_cmp.add_argument("--candidate", required=True, help="Candidate harness X trial JSON")
    sp_cmp.add_argument("--baseline", required=True, help="Baseline harness Y trial JSON")
    sp_cmp.add_argument("--stateless", default=None, help="Optional stateless-control trial JSON")
    sp_cmp.add_argument("--lam", type=float, default=0.1, help="Work-ratio weight lambda")
    sp_cmp.add_argument(
        "--model-scale",
        action="append",
        default=[],
        help="Relative cost scale MODEL=SCALE required when comparing multi-model regimes",
    )
    sp_cmp.set_defaults(func=_cmd_compare)

    sp_fr = sub.add_parser("frontier", help="List unmogged trials on the (M, W) -> score lattice")
    sp_fr.add_argument("trials", nargs="+", help="Saved trial JSON files for the same episode_id")
    sp_fr.set_defaults(func=_cmd_frontier)

    sp_hp = sub.add_parser("run-hermes-pair", help="Run baseline vs candidate Hermes configuration on ledger repo chain")
    sp_hp.add_argument("--upstream", required=True, help="Upstream inference API base URL")
    sp_hp.add_argument("--model", required=True, help="Primary model ID")
    sp_hp.add_argument("--provider", default="custom", help="Hermes provider slug (default: custom)")
    sp_hp.add_argument("--hermes-bin", default="hermes", help="Path to hermes CLI binary")
    sp_hp.add_argument("--window", type=int, default=8192, help="Enforced active context ceiling W")
    sp_hp.add_argument("--distractors", type=int, default=1, help="Intermediate reset sessions")
    sp_hp.add_argument("--baseline-id", default="harness_y", help="Label for baseline harness Y")
    sp_hp.add_argument("--candidate-id", default="harness_x", help="Label for candidate harness X")
    sp_hp.add_argument("--baseline-extra-model", action="append", default=[], help="Extra model in baseline mask")
    sp_hp.add_argument("--candidate-extra-model", action="append", default=[], help="Extra model in candidate mask")
    sp_hp.add_argument("--memory-provider", default=None, help="Candidate memory.provider value")
    sp_hp.add_argument("--context-engine", default=None, help="Candidate context.engine value")
    sp_hp.add_argument("--plugin-dir", action="append", default=[], help="Plugin directory staged into candidate HERMES_HOME")
    sp_hp.add_argument("--model-scale", action="append", default=[], help="Relative scale MODEL=SCALE for multi-model regimes")
    sp_hp.add_argument("--out-dir", default=None, help="Directory to write baseline.json and candidate.json")
    sp_hp.add_argument("--lam", type=float, default=0.1, help="Work-ratio weight lambda")
    sp_hp.set_defaults(func=_cmd_run_hermes_pair)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
