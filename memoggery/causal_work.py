"""Product-space causal work metering, variance subtyping, and physical-regime projections."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Optional, Sequence

from .types import CallRecord, CausalWork, ModelWork, RegimeProjection

# Whitespace-attached word/symbol canonical tokenization matching BPE pre-tokenization scale.
_TOKEN_RE = re.compile(r"\s*\w+|\s*[^\w\s]+", re.UNICODE)


def canonical_tokenize(text: str) -> tuple[str, ...]:
    """Deterministically split serialized request text into canonical token units."""
    if not text:
        return ()
    return tuple(_TOKEN_RE.findall(text))


def longest_common_prefix_len(a: Sequence[str], b: Sequence[str]) -> int:
    """Token-level longest common prefix length ``LCP(a, b)``."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def effective_window(window_ceiling_tokens: int) -> float:
    """Map ``W`` onto ``(0, +inf]`` where ``0`` (unbounded) is ``+inf`` (largest window demand)."""
    return math.inf if int(window_ceiling_tokens) <= 0 else float(int(window_ceiling_tokens))


def compare_capability_inputs(
    *,
    mask_x: frozenset[str],
    window_x: int,
    off_wire_x: Mapping[str, Any] | None,
    mask_y: frozenset[str],
    window_y: int,
    off_wire_y: Mapping[str, Any] | None,
) -> tuple[bool, bool]:
    """Return ``(cap_le, cap_lt)`` for contravariant capability spec ``Cap = (M, W_eff, off_wire)``."""
    ox = dict(off_wire_x or {})
    oy = dict(off_wire_y or {})
    off_le = (not ox) or (ox == oy)
    off_lt = (not ox) and bool(oy)

    wx = effective_window(window_x)
    wy = effective_window(window_y)
    cap_le = (mask_x <= mask_y) and (wx <= wy) and off_le
    cap_lt = cap_le and ((mask_x < mask_y) or (wx < wy) or off_lt)
    return cap_le, cap_lt


def compare_work_vectors(work_x: CausalWork, work_y: CausalWork) -> tuple[bool, bool]:
    """Return ``(v_le, v_lt)`` over the product space ``oplus_m R^4_{>=0}``."""
    all_models = work_x.models() | work_y.models()
    strict_any = False
    for m in all_models:
        xm = work_x.work_for(m).component_tuple()
        ym = work_y.work_for(m).component_tuple()
        for x, y in zip(xm, ym):
            if x > y:
                return False, False
            if x < y:
                strict_any = True
    return True, strict_any


def is_strict_subtype(
    *,
    in_le: bool,
    in_lt: bool,
    out_x: float,
    out_y: float,
) -> bool:
    """Exact function-variance strict subtyping: ``In(X) <= In(Y)``, ``Out(X) >= Out(Y)``, >=1 strict."""
    return in_le and (out_x >= out_y) and ((out_x > out_y) or in_lt)


class PrefixTrieTracker:
    """Online prefix trie computing ``tree_lcp = max_{j < i} LCP(x_j, x_i)`` and ``linear_lcp``."""

    def __init__(self) -> None:
        self._root: dict[str, Any] = {}
        self._prev: tuple[str, ...] = ()

    def observe(self, tokens: Sequence[str]) -> tuple[int, int]:
        """Insert ``tokens`` and return ``(tree_lcp, linear_lcp)`` in ``O(|tokens|)``."""
        seq = tuple(tokens)
        linear_lcp = longest_common_prefix_len(self._prev, seq) if self._prev else 0

        node = self._root
        tree_lcp = 0
        matched = True
        for tok in seq:
            if matched and tok in node:
                node = node[tok]
                tree_lcp += 1
            else:
                matched = False
                nxt: dict[str, Any] = {}
                node[tok] = nxt
                node = nxt

        self._prev = seq
        return tree_lcp, linear_lcp


class PartitionedPrefixTracker:
    """Per-model isolated prefix tries so distinct models never share or break each other's KV state."""

    def __init__(self) -> None:
        self._tries: dict[str, PrefixTrieTracker] = {}

    def observe(self, model_id: str, tokens: Sequence[str]) -> tuple[int, int]:
        key = model_id or "unknown"
        trie = self._tries.get(key)
        if trie is None:
            trie = PrefixTrieTracker()
            self._tries[key] = trie
        return trie.observe(tokens)

    def clear(self) -> None:
        self._tries.clear()


def aggregate_causal_work(calls: Sequence[CallRecord]) -> CausalWork:
    """Aggregate wire ``CallRecord``s into per-model ``ModelWork`` vectors plus raw totals."""
    acc: dict[str, list[Any]] = {}
    usage_totals: dict[str, int] = {}

    for c in calls:
        m_key = c.model_id or "unknown"
        row = acc.get(m_key)
        if row is None:
            row = [0, 0, 0, 0, 0, 0, 0, 0, 0, set()]
            acc[m_key] = row
        row[9].add(c.lane)
        if c.mask_rejected:
            row[8] += 1
            continue
        if c.overflow_rejected:
            row[7] += 1
            continue
        li = max(0, int(c.input_tokens))
        pi = max(0, min(li, int(c.tree_lcp_tokens)))
        pl = max(0, min(li, int(c.linear_lcp_tokens)))
        oi = max(0, int(c.output_tokens))
        churn = li - pi

        row[0] += li
        row[1] += churn
        row[2] += li - pl
        row[3] += oi
        row[4] += 1
        if li > row[5]:
            row[5] = li
        row[6] += (li * li) - (pi * pi)

        for k, val in (c.provider_usage or {}).items():
            if isinstance(val, int) and not isinstance(val, bool):
                usage_totals[k] = usage_totals.get(k, 0) + val

    by_model: dict[str, ModelWork] = {}
    tot_read = 0
    tot_churn = 0
    tot_lin = 0
    tot_gen = 0
    tot_calls = 0
    tot_lmax = 0
    tot_quad = 0
    tot_ovf = 0
    tot_mrej = 0

    for m_key in sorted(acc):
        vr, vc, vlc, vg, cnt, lm, qw, ovf, mrej, lanes_set = acc[m_key]
        reuse = (1.0 - (vc / vr)) if vr > 0 else 0.0
        by_model[m_key] = ModelWork(
            model_id=m_key,
            v_read=vr,
            v_churn=vc,
            v_linear_churn=vlc,
            v_gen=vg,
            call_count=cnt,
            l_max=lm,
            quad_attn_work=qw,
            overflow_rejections=ovf,
            mask_rejections=mrej,
            prefix_reuse_ratio=reuse,
            lanes=tuple(sorted(lanes_set)),
        )
        tot_read += vr
        tot_churn += vc
        tot_lin += vlc
        tot_gen += vg
        tot_calls += cnt
        if lm > tot_lmax:
            tot_lmax = lm
        tot_quad += qw
        tot_ovf += ovf
        tot_mrej += mrej

    tot_reuse = (1.0 - (tot_churn / tot_read)) if tot_read > 0 else 0.0
    return CausalWork(
        by_model=by_model,
        v_read=tot_read,
        v_churn=tot_churn,
        v_linear_churn=tot_lin,
        v_gen=tot_gen,
        call_count=tot_calls,
        l_max=tot_lmax,
        quad_attn_work=tot_quad,
        overflow_rejections=tot_ovf,
        mask_rejections=tot_mrej,
        prefix_reuse_ratio=tot_reuse,
        provider_usage_totals=usage_totals,
    )


def strictly_pareto_dominates(
    candidate_score: float,
    baseline_score: float,
    candidate_work: CausalWork,
    baseline_work: CausalWork,
    *,
    candidate_mask: frozenset[str] | None = None,
    baseline_mask: frozenset[str] | None = None,
    candidate_window: int = 0,
    baseline_window: int = 0,
    candidate_off_wire: Mapping[str, Any] | None = None,
    baseline_off_wire: Mapping[str, Any] | None = None,
) -> bool:
    """Strict function-variance dominance at full resource spec ``(M, W_eff, off_wire, v) -> score``."""
    mx = candidate_mask if candidate_mask is not None else candidate_work.models()
    my = baseline_mask if baseline_mask is not None else baseline_work.models()
    cap_le, cap_lt = compare_capability_inputs(
        mask_x=mx,
        window_x=candidate_window,
        off_wire_x=candidate_off_wire,
        mask_y=my,
        window_y=baseline_window,
        off_wire_y=baseline_off_wire,
    )
    v_le, v_lt = compare_work_vectors(candidate_work, baseline_work)
    return is_strict_subtype(
        in_le=(cap_le and v_le),
        in_lt=(cap_le and v_le and (cap_lt or v_lt)),
        out_x=candidate_score,
        out_y=baseline_score,
    )


DEFAULT_REGIMES: dict[str, dict[str, float]] = {
    "stateless": {"read": 1.0, "churn": 0.0, "reuse": 0.0, "output": 5.0},
    "prefix_kv": {"read": 0.0, "churn": 1.0, "reuse": 0.1, "output": 5.0},
    "write_kv": {"read": 0.0, "churn": 1.25, "reuse": 0.1, "output": 5.0},
    "ssm_linear": {"read": 0.0, "churn": 1.0, "reuse": 0.0, "output": 2.0},
}


def model_regime_cost(work: ModelWork, weights: Mapping[str, float]) -> float:
    """Evaluate single-model physical regime cost ``Phi_A(v_m)``."""
    reuse_tokens = max(0, work.v_read - work.v_churn)
    return (
        weights.get("read", 0.0) * work.v_read
        + weights.get("churn", 0.0) * work.v_churn
        + weights.get("reuse", 0.0) * reuse_tokens
        + weights.get("output", 0.0) * work.v_gen
    )


def project_regimes(
    *,
    candidate_score: float,
    baseline_score: float,
    candidate_work: CausalWork,
    baseline_work: CausalWork,
    lam: float = 0.1,
    model_scales: Optional[Mapping[str, float]] = None,
    regimes: Optional[Mapping[str, Mapping[str, float]]] = None,
    off_wire_unaccounted: bool = False,
) -> tuple[RegimeProjection, ...]:
    """Compute symmetric scale-weighted work ratios ``sum_m s_m Phi_A(v_m(X)) / sum_m s_m Phi_A(v_m(Y))``."""
    reg_map = regimes if regimes is not None else DEFAULT_REGIMES
    all_models = sorted(candidate_work.models() | baseline_work.models())

    scales: dict[str, float] = {}
    if model_scales:
        for k, v in model_scales.items():
            fv = float(v)
            if fv <= 0.0 or not math.isfinite(fv):
                raise ValueError(f"model_scales[{k!r}] must be finite and > 0, got {v!r}")
            scales[k] = fv
    if len(all_models) == 1 and all_models[0] not in scales:
        scales[all_models[0]] = 1.0

    uncalibrated = tuple(m for m in all_models if m not in scales)
    score_diff = candidate_score - baseline_score

    out: list[RegimeProjection] = []
    for name, weights in reg_map.items():
        if uncalibrated or off_wire_unaccounted:
            out.append(
                RegimeProjection(
                    regime=name,
                    baseline_cost=None,
                    candidate_cost=None,
                    ratio=None,
                    net_gain=None,
                    uncalibrated_models=uncalibrated,
                )
            )
            continue
        b_cost = sum(scales[m] * model_regime_cost(baseline_work.work_for(m), weights) for m in all_models)
        c_cost = sum(scales[m] * model_regime_cost(candidate_work.work_for(m), weights) for m in all_models)
        ratio = (c_cost / b_cost) if b_cost > 0 else (1.0 if c_cost == 0 else math.inf)
        net_gain = score_diff - lam * (ratio - 1.0) if math.isfinite(ratio) else -math.inf
        out.append(
            RegimeProjection(
                regime=name,
                baseline_cost=b_cost,
                candidate_cost=c_cost,
                ratio=ratio,
                net_gain=net_gain,
                uncalibrated_models=(),
            )
        )
    return tuple(out)
