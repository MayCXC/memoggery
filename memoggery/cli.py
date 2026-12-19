"""CLI entrypoint for ``memog``."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from .causal_work import effective_window
from .harness import Harness, HermesHarness, StatelessControlHarness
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


def _fmt_mask(mask: Sequence[str]) -> str:
    return "{" + ", ".join(mask) + "}"


def _fmt_w(w: int) -> str:
    return "inf" if int(w) <= 0 else str(int(w))


def _fmt_opt_float(val: float | None, *, signed: bool = True) -> str:
    if val is None:
        return "n/a"
    return f"{val:+.4f}" if signed else f"{val:.4f}"


def _parse_kv_options(items: Sequence[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE for --harness-opt, got {item!r}")
        k, raw = item.split("=", 1)
        key = k.strip()
        val: Any = raw.strip()
        try:
            val = json.loads(val)
        except Exception:
            pass
        if key in out:
            existing = out[key]
            out[key] = [*existing, val] if isinstance(existing, list) else [existing, val]
        else:
            out[key] = val
    return out


def resolve_harness(
    spec: str,
    *,
    harness_id: str,
    model_id: str,
    extra_models: Sequence[str] = (),
    options: dict[str, Any] | None = None,
) -> Harness:
    """Instantiate a built-in harness adapter (``stateless``, ``hermes``) or ``module:factory`` callable."""
    opts = dict(options or {})
    if spec == "stateless":
        return StatelessControlHarness(
            harness_id=harness_id,
            model_id=model_id,
            **opts,
        )
    if spec == "hermes":
        raw_plugins = opts.pop("plugin_dir", ())
        if isinstance(raw_plugins, (str, Path)):
            plugin_dirs = (Path(raw_plugins),)
        else:
            plugin_dirs = tuple(Path(p) for p in raw_plugins)
        return HermesHarness(
            harness_id=harness_id,
            model_id=model_id,
            extra_models=extra_models,
            plugin_dirs=plugin_dirs,
            **opts,
        )
    if ":" in spec:
        mod_name, attr_name = spec.split(":", 1)
        factory = getattr(importlib.import_module(mod_name), attr_name)
        return factory(
            harness_id=harness_id,
            model_id=model_id,
            extra_models=tuple(extra_models),
            **opts,
        )
    raise ValueError(f"Unknown harness spec {spec!r}; use 'stateless', 'hermes', or 'module:factory'")


def format_comparison_text(
    *,
    candidate: TrialResult,
    baseline: TrialResult,
    stateless: TrialResult | None = None,
) -> str:
    cmp = compare_harnesses(
        candidate=candidate,
        baseline=baseline,
        stateless=stateless,
    )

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
        lines.append("  off-wire compute declared")

    lines.append("  wire work by model (X vs Y):")
    for m, ratios in cmp.by_model_ratios.items():
        xm = candidate.work.work_for(m)
        ym = baseline.work.work_for(m)
        ratio_str = "  ".join(f"{k}={v:.3f}x" for k, v in ratios.items())
        lines.append(
            f"    {m}: X=(read={xm.v_read}, churn={xm.v_churn}, gen={xm.v_gen}, M={xm.call_count}, reuse={xm.prefix_reuse_ratio:.3f}) "
            f"vs Y=(read={ym.v_read}, churn={ym.v_churn}, gen={ym.v_gen}, M={ym.call_count}, reuse={ym.prefix_reuse_ratio:.3f}) | {ratio_str}"
        )

    return "\n".join(lines)


def _cmd_run(args: argparse.Namespace) -> int:
    if args.workload == "ledger_chain":
        workload = build_ledger_repo_chain(
            window_ceiling_tokens=args.window,
            distractor_sessions=args.distractors,
        )
    else:
        raise ValueError(f"Unknown workload {args.workload!r}; supported: ledger_chain")

    opts = _parse_kv_options(args.harness_opt)
    harness = resolve_harness(
        args.harness,
        harness_id=args.harness_id or args.harness,
        model_id=args.model,
        extra_models=args.extra_model or (),
        options=opts,
    )
    result = run_trial(harness=harness, workload=workload, upstream_url=args.upstream)
    payload = json.dumps(trial_to_dict(result), indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload, encoding="utf-8")
    print(
        f"memog run | {result.harness_id} | episode={result.episode_id} | "
        f"score={result.score:.4f} | mask={_fmt_mask(result.model_mask)} | W={_fmt_w(result.window_ceiling_tokens)}"
    )
    return 0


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
    print(format_comparison_text(candidate=cand, baseline=base, stateless=stateless))
    return 0


def _cmd_frontier(args: argparse.Namespace) -> int:
    trials = [trial_from_dict(json.loads(Path(p).read_text(encoding="utf-8"))) for p in args.trials]
    front = lattice_frontier(trials)
    print(f"memog frontier ({len(front)}/{len(trials)} unmogged):")
    for t in sorted(front, key=lambda r: (len(r.model_mask), effective_window(r.window_ceiling_tokens), -r.score, r.harness_id)):
        print(f"  {t.harness_id:<20} score={t.score:.4f}  mask={_fmt_mask(t.model_mask)}  W={_fmt_w(t.window_ceiling_tokens)}")
    return 0


def _cmd_decay(args: argparse.Namespace) -> int:
    trials = [trial_from_dict(json.loads(Path(p).read_text(encoding="utf-8"))) for p in args.trials]
    by_harness: dict[str, list[CheckpointOutcome]] = {}
    for t in trials:
        by_harness.setdefault(t.harness_id, []).extend(t.checkpoints)
    for hid, cps in sorted(by_harness.items()):
        s = estimate_decay_surface(harness_id=hid, checkpoints=cps, tolerance=args.tolerance)
        print(
            f"memog decay | {hid} (n={s.n_points}): "
            f"s0={_fmt_opt_float(s.score_origin, signed=False)}  "
            f"dS/dlog2(1+Ds)={_fmt_opt_float(s.slope_delta_s)}  "
            f"dS/dlog2(1+Dtau)={_fmt_opt_float(s.slope_delta_tau)}  "
            f"c={_fmt_opt_float(s.interaction_curvature)}  "
            f"s*={s.capacity_s_star}  tau*={s.capacity_tau_star}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="memog", description="Evaluate and compare agent memory harnesses")
    sub = p.add_subparsers(dest="command", required=True)

    sp_run = sub.add_parser("run", help="Run one harness on a workload and save a trial JSON")
    sp_run.add_argument("--harness", required=True, help="Adapter name ('stateless', 'hermes') or 'module:factory'")
    sp_run.add_argument("--harness-id", default=None, help="Label recorded in the trial JSON")
    sp_run.add_argument("--harness-opt", action="append", default=[], help="Adapter option KEY=VALUE (repeatable)")
    sp_run.add_argument("--upstream", required=True, help="Upstream inference API base URL")
    sp_run.add_argument("--model", required=True, help="Primary model ID")
    sp_run.add_argument("--extra-model", action="append", default=[], help="Additional model ID in model_mask")
    sp_run.add_argument("--workload", default="ledger_chain", help="Workload name (default: ledger_chain)")
    sp_run.add_argument("--window", type=int, default=8192, help="Enforced active context ceiling W (0 = unbounded)")
    sp_run.add_argument("--distractors", type=int, default=1, help="Intermediate reset sessions")
    sp_run.add_argument("--out", default=None, help="Output path for trial JSON")
    sp_run.set_defaults(func=_cmd_run)

    sp_cmp = sub.add_parser("compare", help="Compare two saved trial JSON files on the same episode")
    sp_cmp.add_argument("--candidate", required=True, help="Candidate harness X trial JSON")
    sp_cmp.add_argument("--baseline", required=True, help="Baseline harness Y trial JSON")
    sp_cmp.add_argument("--stateless", default=None, help="Optional stateless-control trial JSON")
    sp_cmp.set_defaults(func=_cmd_compare)

    sp_fr = sub.add_parser("frontier", help="List unmogged trials on the same episode")
    sp_fr.add_argument("trials", nargs="+", help="Saved trial JSON files for the same episode_id")
    sp_fr.set_defaults(func=_cmd_frontier)

    sp_dec = sub.add_parser("decay", help="Fit 2D (Delta_s, Delta_tau) score decay across sweep trial JSON files")
    sp_dec.add_argument("trials", nargs="+", help="Saved trial JSON files across a sweep")
    sp_dec.add_argument("--tolerance", type=float, default=0.05, help="Loss tolerance for (s*, tau*) capacity")
    sp_dec.set_defaults(func=_cmd_decay)

    sp_proxy = sub.add_parser("proxy", help="Run local wire-metering, model-mask, and window-ceiling proxy")
    sp_proxy.add_argument("--upstream", required=True, help="Upstream inference API base URL")
    sp_proxy.add_argument("--window", type=int, default=8192, help="Enforced active context ceiling W (0 = unbounded)")
    sp_proxy.add_argument("--allow-model", action="append", default=[], help="Model ID permitted in model mask")
    sp_proxy.add_argument("--out", default=None, help="Optional JSON path for CausalWork summary on exit")
    sp_proxy.set_defaults(func=_cmd_proxy)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
