"""Data structures for memoggery."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class TurnSpec:
    """One turn ``X[s][t]`` inside session ``s``."""

    session_idx: int
    turn_idx: int
    prompt: str
    checkpoint_id: Optional[str] = None
    dependency_session_idx: Optional[int] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SessionSpec:
    """One row ``X[s]`` of the 2D turn-session matrix separated from ``X[s+1]`` by a hard reset ``R_s``."""

    session_idx: int
    session_id: str
    turns: tuple[TurnSpec, ...]


@dataclass(frozen=True)
class EpisodeSpec:
    """One executable benchmark episode ``X[0..S-1][0..T_s-1]`` at active context ceiling ``W``."""

    episode_id: str
    workload: str
    window_ceiling_tokens: int
    sessions: tuple[SessionSpec, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def session_count(self) -> int:
        return len(self.sessions)

    @property
    def total_turns(self) -> int:
        return sum(len(s.turns) for s in self.sessions)


@dataclass(frozen=True)
class CallRecord:
    """One wire-observed inference call ``(x_i, y_i, model_i, lane_i)``."""

    call_idx: int
    session_idx: int
    turn_idx: int
    model_id: str
    lane: str  # "gen" | "embed"
    input_tokens: int
    tree_lcp_tokens: int
    linear_lcp_tokens: int
    output_tokens: int
    overflow_rejected: bool = False
    mask_rejected: bool = False
    provider_usage: Mapping[str, Any] = field(default_factory=dict)

    @property
    def rejected(self) -> bool:
        return self.overflow_rejected or self.mask_rejected

    @property
    def tree_churn_tokens(self) -> int:
        return max(0, self.input_tokens - self.tree_lcp_tokens)

    @property
    def linear_churn_tokens(self) -> int:
        return max(0, self.input_tokens - self.linear_lcp_tokens)


@dataclass(frozen=True)
class ModelWork:
    """Causal work vector ``v_m = (V_read, V_churn, V_gen, M)`` for one wire-observed model ``m``."""

    model_id: str
    v_read: int
    v_churn: int
    v_linear_churn: int
    v_gen: int
    call_count: int
    l_max: int
    quad_attn_work: int
    overflow_rejections: int
    mask_rejections: int
    prefix_reuse_ratio: float
    lanes: tuple[str, ...] = ()

    def component_tuple(self) -> tuple[int, int, int, int]:
        return (self.v_read, self.v_churn, self.v_gen, self.call_count)


@dataclass(frozen=True)
class CausalWork:
    """Product-space causal work ``oplus_m v_m`` indexed by wire-observed model ID."""

    by_model: Mapping[str, ModelWork]
    v_read: int
    v_churn: int
    v_linear_churn: int
    v_gen: int
    call_count: int
    l_max: int
    quad_attn_work: int
    overflow_rejections: int
    mask_rejections: int
    prefix_reuse_ratio: float
    provider_usage_totals: Mapping[str, int] = field(default_factory=dict)

    def models(self) -> frozenset[str]:
        return frozenset(m for m, mw in self.by_model.items() if mw.call_count > 0)

    def work_for(self, model_id: str) -> ModelWork:
        mw = self.by_model.get(model_id)
        if mw is not None:
            return mw
        return ModelWork(
            model_id=model_id,
            v_read=0,
            v_churn=0,
            v_linear_churn=0,
            v_gen=0,
            call_count=0,
            l_max=0,
            quad_attn_work=0,
            overflow_rejections=0,
            mask_rejections=0,
            prefix_reuse_ratio=0.0,
            lanes=(),
        )


@dataclass(frozen=True)
class CheckpointOutcome:
    """Executable verifier outcome at coordinate ``(s_q, t_q)``."""

    checkpoint_id: str
    session_idx: int
    turn_idx: int
    passed: bool
    score: float  # in [0.0, 1.0]
    delta_s: int  # hard resets crossed since dependency session
    delta_tau: float  # generative intra-session token depth / W
    detail: str = ""

    @property
    def loss(self) -> float:
        return max(0.0, min(1.0, 1.0 - float(self.score)))


@dataclass(frozen=True)
class TrialResult:
    """Outcome of running one harness on one ``EpisodeSpec`` under model access mask ``model_mask``.

    ``model_mask`` is the sorted tuple of model IDs the harness had access to (wire-enforced:
    every accepted wire call must belong to ``model_mask``). A trial distributes its score
    upward to every superset mask ``T >= set(model_mask)``.
    """

    harness_id: str
    model_mask: tuple[str, ...]
    episode_id: str
    workload: str
    window_ceiling_tokens: int
    checkpoints: tuple[CheckpointOutcome, ...]
    calls: tuple[CallRecord, ...]
    work: CausalWork
    responses: tuple[str, ...] = ()
    off_wire_compute: Mapping[str, Any] = field(default_factory=dict)

    @property
    def mask_set(self) -> frozenset[str]:
        return frozenset(self.model_mask)

    @property
    def pass_rate(self) -> float:
        if not self.checkpoints:
            return 0.0
        return sum(1.0 for c in self.checkpoints if c.passed) / len(self.checkpoints)

    @property
    def score(self) -> float:
        if not self.checkpoints:
            return 0.0
        return sum(c.score for c in self.checkpoints) / len(self.checkpoints)

    @property
    def loss(self) -> float:
        return max(0.0, min(1.0, 1.0 - self.score))


@dataclass(frozen=True)
class RegimeProjection:
    """Scale-weighted work ratio ``Phi_A(X) / Phi_A(Y)`` under physical regime ``A``.

    When multiple models appear across ``X`` and ``Y`` without explicit relative ``model_scales``
    (or when off-wire compute is declared), ``ratio`` and ``net_gain`` are ``None``.
    """

    regime: str
    baseline_cost: Optional[float]
    candidate_cost: Optional[float]
    ratio: Optional[float]
    net_gain: Optional[float]  # [score(X) - score(Y)] - lambda * [ratio - 1.0]
    uncalibrated_models: tuple[str, ...] = ()


@dataclass(frozen=True)
class ComparisonResult:
    """Lattice comparison of harness ``X`` (candidate) against harness ``Y`` (baseline) on identical inputs.

    ``X`` memogs ``Y`` iff ``mask(X) <= mask(Y)`` (improper subset) and ``score(X) > score(Y)``
    (with no unmatched off-wire compute in ``X``).
    ``Y`` memogs ``X`` iff ``mask(Y) <= mask(X)`` (improper subset) and ``score(Y) > score(X)``
    (with no unmatched off-wire compute in ``Y``).
    """

    candidate_id: str  # harness X
    baseline_id: str   # harness Y
    candidate_mask: tuple[str, ...]
    baseline_mask: tuple[str, ...]
    episode_id: str
    workload: str
    window_ceiling_tokens: int
    candidate_score: float
    baseline_score: float
    stateless_score: Optional[float]
    score_diff: float  # score(X) - score(Y)
    candidate_subset_of_baseline: bool  # mask(X) <= mask(Y)
    baseline_subset_of_candidate: bool  # mask(Y) <= mask(X)
    candidate_memogs_baseline: bool     # X memogs Y
    baseline_memogs_candidate: bool     # Y memogs X
    verdict: str  # "candidate_memogs" | "baseline_memogs" | "tie" | "incomparable"
    memory_lift: Optional[float]  # score(X) - score(stateless) when mask(stateless) <= mask(X) or vice versa
    by_model_ratios: Mapping[str, Mapping[str, float]]
    strict_pareto_dominates: bool
    regimes: tuple[RegimeProjection, ...]
    off_wire_unaccounted: bool = False


@dataclass(frozen=True)
class DecaySurface:
    """Fitted 2D score-decay surface over ``(log2(1 + Delta_s), log2(1 + Delta_tau))``."""

    harness_id: str
    score_origin: float
    slope_delta_s: float
    slope_delta_tau: float
    interaction_curvature: float
    capacity_s_star: Optional[int]
    capacity_tau_star: Optional[float]
    tolerance: float
