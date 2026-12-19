"""Product-space causal work metering and function-variance subtyping order.

Every harness trial is a map ``H : In -> Out`` ordered contravariantly on demanded inputs
``In`` and covariantly on delivered score ``Out``:

    X <: Y   iff   In(X) <= In(Y)  and  Out(X) >= Out(Y)
    X <  Y   iff   X <: Y  and  not (Y <: X)

where ``In`` is either capability inputs ``(M, W_eff, C_off)`` (giving ``memogs``) or
work-inclusive inputs ``(M, W_eff, C_off, oplus_m v_m)`` (giving work-level Pareto dominance).
"""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

from .types import CallRecord, CausalWork, ModelWork, TrialResult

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
    """Map ``W`` onto ``(0, +inf]`` where ``0`` (unbounded) is ``+inf``."""
    return math.inf if int(window_ceiling_tokens) <= 0 else float(int(window_ceiling_tokens))


def spec_le(
    *,
    mask_x: frozenset[str],
    window_x: int,
    off_wire_x: Mapping[str, Any] | None,
    mask_y: frozenset[str],
    window_y: int,
    off_wire_y: Mapping[str, Any] | None,
) -> bool:
    """Contravariant input order ``(M, W_eff, C_off)``: ``M_x <= M_y``, ``W_x <= W_y``, ``C_x <= C_y``.

    ``C_off`` uses the flat pointed poset (``{} <= c`` for all ``c``, and ``a <= b`` iff ``a == b``).
    """
    ox = dict(off_wire_x or {})
    oy = dict(off_wire_y or {})
    off_le = (not ox) or (ox == oy)
    return (mask_x <= mask_y) and (effective_window(window_x) <= effective_window(window_y)) and off_le


def work_le(work_x: CausalWork, work_y: CausalWork) -> bool:
    """Product-space work order ``v_m(X) <= v_m(Y)`` componentwise for every model ``m``."""
    for m in work_x.models() | work_y.models():
        xm = work_x.work_for(m).component_tuple()
        ym = work_y.work_for(m).component_tuple()
        if any(x > y for x, y in zip(xm, ym)):
            return False
    return True


def subtypes(x: TrialResult, y: TrialResult, *, include_work: bool = False) -> bool:
    """Function-variance subtyping preorder ``X <: Y`` (contravariant in ``In``, covariant in ``score``)."""
    in_le = spec_le(
        mask_x=x.mask_set,
        window_x=x.window_ceiling_tokens,
        off_wire_x=x.off_wire_compute,
        mask_y=y.mask_set,
        window_y=y.window_ceiling_tokens,
        off_wire_y=y.off_wire_compute,
    )
    if include_work:
        in_le = in_le and work_le(x.work, y.work)
    return in_le and (x.score >= y.score)


def strictly_subtypes(x: TrialResult, y: TrialResult, *, include_work: bool = False) -> bool:
    """Strict function-variance order ``X < Y`` defined as ``X <: Y and not (Y <: X)``."""
    return subtypes(x, y, include_work=include_work) and not subtypes(y, x, include_work=include_work)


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
