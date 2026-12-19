"""Verification suite for memoggery."""

from __future__ import annotations

import json
import math
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping

import pytest

from memoggery import (
    CallRecord,
    CheckpointOutcome,
    HermesHarness,
    PartitionedPrefixTracker,
    PrefixTrieTracker,
    RepoChainWorkload,
    StatelessControlHarness,
    TrialResult,
    WireMeteringProxy,
    aggregate_causal_work,
    best_score_for_mask,
    build_ledger_repo_chain,
    canonical_tokenize,
    canonicalize_request_prefix,
    compare_harnesses,
    dyadic_schedule,
    effective_window,
    estimate_decay_surface,
    lattice_frontier,
    memogs,
    run_trial,
    strictly_subtypes,
    subtypes,
)
from memoggery.cli import format_comparison_text, resolve_harness, trial_from_dict, trial_to_dict


def _make_openai_response(text: str, *, prompt_tokens: int = 10, completion_tokens: int = 5) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _post_json(url: str, payload: Mapping[str, Any], headers: Mapping[str, str] | None = None) -> tuple[int, dict[str, Any]]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=hdrs,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def _synthetic_trial(
    *,
    harness_id: str,
    model_mask: Iterable[str],
    score: float,
    window: int = 8192,
    calls: tuple[CallRecord, ...] = (),
    off_wire_compute: Mapping[str, Any] | None = None,
) -> TrialResult:
    mask = tuple(sorted(set(model_mask)))
    return TrialResult(
        harness_id=harness_id,
        model_mask=mask,
        episode_id="ep_1",
        workload="repo_chain",
        window_ceiling_tokens=window,
        checkpoints=(
            CheckpointOutcome(
                checkpoint_id="cp_0",
                session_idx=1,
                turn_idx=0,
                passed=(score >= 1.0),
                score=score,
                delta_s=1,
                delta_tau=(200 / window) if window > 0 else 0.0,
                delta_tok_exo=200,
            ),
        ),
        calls=calls,
        work=aggregate_causal_work(calls),
        off_wire_compute=dict(off_wire_compute or {}),
    )


def test_function_variance_lattice_models_windows_and_saturation_ties() -> None:
    t_a_low = _synthetic_trial(harness_id="a_low", model_mask={"A"}, window=8192, score=0.60)
    t_a_high = _synthetic_trial(harness_id="a_high", model_mask={"A"}, window=8192, score=0.80)
    t_ab_mid = _synthetic_trial(harness_id="ab_mid", model_mask={"A", "B"}, window=8192, score=0.75)
    t_ab_top = _synthetic_trial(harness_id="ab_top", model_mask={"A", "B"}, window=8192, score=0.90)
    t_b_only = _synthetic_trial(harness_id="b_only", model_mask={"B"}, window=8192, score=0.85)

    # 1. Equal (M, W): higher score memogs
    assert memogs(t_a_high, t_a_low) is True
    assert memogs(t_a_low, t_a_high) is False

    # 2. Strict subset {A} < {A, B}: a_high (0.80) memogs ab_mid (0.75)
    assert memogs(t_a_high, t_ab_mid) is True
    cmp_sub = compare_harnesses(candidate=t_a_high, baseline=t_ab_mid)
    assert cmp_sub.verdict == "candidate_memogs"
    assert cmp_sub.candidate_subtypes_baseline is True
    assert cmp_sub.baseline_subtypes_candidate is False

    # 3. Superset {A, B} beating subset {A}: incomparable
    assert memogs(t_ab_top, t_a_high) is False
    assert compare_harnesses(candidate=t_ab_top, baseline=t_a_high).verdict == "incomparable"

    # 4. Disjoint masks {A} vs {B}: incomparable
    assert compare_harnesses(candidate=t_b_only, baseline=t_a_high).verdict == "incomparable"

    # 5. Contravariant window ceiling W: 8K scoring 0.80 memogs 128K scoring 0.80 AND unbounded (W=0 -> +inf)!
    t_a_128k_same = _synthetic_trial(harness_id="a_128k", model_mask={"A"}, window=131072, score=0.80)
    t_a_unbounded = _synthetic_trial(harness_id="a_inf", model_mask={"A"}, window=0, score=0.80)
    t_a_128k_higher = _synthetic_trial(harness_id="a_128k_hi", model_mask={"A"}, window=131072, score=0.95)

    assert effective_window(0) == math.inf
    assert memogs(t_a_high, t_a_128k_same) is True
    assert memogs(t_a_high, t_a_unbounded) is True
    # Unbounded W=0 NEVER claims smaller window than finite 8K!
    assert memogs(t_a_unbounded, t_a_high) is False
    # Larger window 128K beating 8K on score is INCOMPARABLE (relied on larger W!)
    assert compare_harnesses(candidate=t_a_128k_higher, baseline=t_a_high).verdict == "incomparable"

    # 6. Saturation tie (score 1.0 == 1.0): strict subset {A} at 8K memogs {A, B} at 128K!
    t_sat_tight = _synthetic_trial(harness_id="sat_tight", model_mask={"A"}, window=8192, score=1.0)
    t_sat_loose = _synthetic_trial(harness_id="sat_loose", model_mask={"A", "B"}, window=131072, score=1.0)
    assert memogs(t_sat_tight, t_sat_loose) is True
    assert compare_harnesses(candidate=t_sat_tight, baseline=t_sat_loose).verdict == "candidate_memogs"

    # 7. Exact memory_lift variance sign: Cap(candidate) <= Cap(stateless) ONLY!
    st_small = _synthetic_trial(harness_id="st_a", model_mask={"A"}, window=8192, score=0.20)
    st_big = _synthetic_trial(harness_id="st_ab", model_mask={"A", "B"}, window=131072, score=0.20)
    assert compare_harnesses(candidate=t_ab_top, baseline=t_ab_mid, stateless=st_small).memory_lift is None
    assert compare_harnesses(candidate=t_a_high, baseline=t_a_low, stateless=st_big).memory_lift == pytest.approx(0.60)

    # 8. Upward score distribution & unified (M, W) frontier
    all_trials = [t_a_low, t_a_high, t_ab_mid, t_ab_top, t_b_only, t_a_128k_same, t_a_unbounded]
    assert best_score_for_mask(all_trials, {"A"}, max_window=8192) == t_a_high
    assert best_score_for_mask(all_trials, {"A", "B"}, max_window=8192) == t_ab_top
    assert best_score_for_mask([t_a_high, t_a_128k_higher], {"A"}, max_window=8192) == t_a_high
    assert best_score_for_mask([t_a_high, t_a_128k_higher], {"A"}, max_window=131072) == t_a_128k_higher

    front = {t.harness_id for t in lattice_frontier(all_trials)}
    assert front == {"a_high", "b_only", "ab_top"}


def test_partitioned_prefix_tracker_isolates_models() -> None:
    tracker = PartitionedPrefixTracker()
    p1 = canonical_tokenize("SYS: rules\nU1: alpha beta gamma")
    p2 = canonical_tokenize("SYS: rules\nU1: alpha beta gamma\nA1: ok\nU2: delta")

    assert tracker.observe("model-A", p1) == (0, 0)
    assert tracker.observe("model-B", p1) == (0, 0)
    assert tracker.observe("model-A", p2) == (len(p1), len(p1))


def test_product_space_pareto_dominance_and_partial_order_axioms() -> None:
    base_calls = (
        CallRecord(0, 0, 0, "m1", "gen", 1000, 0, 0, 100),
        CallRecord(1, 0, 1, "m1", "gen", 1500, 200, 200, 100),
    )
    cand_calls = (
        CallRecord(0, 0, 0, "m1", "gen", 1000, 0, 0, 100),
        CallRecord(1, 0, 1, "m1", "gen", 1500, 1000, 1000, 100),
    )
    extra_calls = (
        CallRecord(0, 0, 0, "m1", "gen", 1000, 0, 0, 80),
        CallRecord(1, 0, 1, "m2", "gen", 400, 0, 0, 40),
    )
    t_base = _synthetic_trial(harness_id="y", model_mask={"m1"}, window=8192, score=0.50, calls=base_calls)
    t_cand = _synthetic_trial(harness_id="x", model_mask={"m1"}, window=8192, score=0.90, calls=cand_calls)
    t_tie_low_work = _synthetic_trial(harness_id="x_tie", model_mask={"m1"}, window=8192, score=1.0, calls=cand_calls)
    t_tie_hi_work = _synthetic_trial(harness_id="y_tie", model_mask={"m1"}, window=8192, score=1.0, calls=base_calls)
    t_wide = _synthetic_trial(harness_id="wide", model_mask={"m1"}, window=16384, score=0.90, calls=cand_calls)
    t_off = _synthetic_trial(harness_id="off", model_mask={"m1"}, window=8192, score=0.90, calls=cand_calls, off_wire_compute={"sft": 100})
    t_extra = _synthetic_trial(harness_id="extra", model_mask={"m1", "m2"}, window=8192, score=0.95, calls=extra_calls)

    # Reflexivity: X <: X, never X < X
    assert subtypes(t_base, t_base, include_work=True) is True
    assert strictly_subtypes(t_base, t_base, include_work=True) is False
    # Strict work-inclusive subtyping (both higher score and equal-score lower churn)
    assert strictly_subtypes(t_cand, t_base, include_work=True) is True
    assert strictly_subtypes(t_tie_low_work, t_tie_hi_work, include_work=True) is True
    # Larger window, off-wire compute, or extra model m2 all fail work-inclusive subtyping
    assert strictly_subtypes(t_wide, t_base, include_work=True) is False
    assert strictly_subtypes(t_off, t_base, include_work=True) is False
    assert t_extra.work.v_read < t_base.work.v_read
    assert strictly_subtypes(t_extra, t_base, include_work=True) is False
    # Transitivity: t_cand <: t_base <: t_worse => t_cand <: t_worse
    t_worse = _synthetic_trial(harness_id="z", model_mask={"m1", "m2"}, window=16384, score=0.40, calls=base_calls)
    assert subtypes(t_cand, t_base, include_work=True) and subtypes(t_base, t_worse, include_work=True)
    assert strictly_subtypes(t_cand, t_worse, include_work=True) is True


def test_generic_cli_harness_resolver() -> None:
    st = resolve_harness("stateless", harness_id="st0", model_id="m1")
    assert isinstance(st, StatelessControlHarness) and st.model_mask == frozenset({"m1"})
    hm = resolve_harness("hermes", harness_id="h0", model_id="m1", extra_models=("m2",))
    assert isinstance(hm, HermesHarness) and hm.model_mask == frozenset({"m1", "m2"})


def test_wire_proxy_enforces_model_mask_per_model_tries_embed_and_ceiling() -> None:
    def echo_handler(path: str, payload: Mapping[str, Any], headers: Mapping[str, str]) -> tuple[int, Mapping[str, Any]]:
        if "embeddings" in path:
            return 200, {"data": [{"embedding": [0.1, 0.2]}], "usage": {"prompt_tokens": 20}}
        if path.endswith("/messages"):
            return 200, {
                "id": "msg_1",
                "type": "message",
                "content": [{"type": "text", "text": "anthropic reply ok"}],
                "usage": {"input_tokens": 12, "output_tokens": 3},
            }
        return 200, _make_openai_response("openai reply ok", prompt_tokens=15, completion_tokens=3)

    with WireMeteringProxy(
        window_ceiling_tokens=60,
        local_handler=echo_handler,
        allowed_models={"m1", "m2", "emb-small"},
    ) as proxy:
        st_probe, body_probe = _post_json(f"{proxy.base_url}/api/show", {"name": "m1"})
        assert st_probe == 200 and "num_ctx 60" in body_probe["parameters"]
        assert len(proxy.records()) == 0

        st_forb, body_forb = _post_json(
            f"{proxy.base_url}/v1/chat/completions",
            {"model": "secret-frontier", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st_forb == 403 and body_forb["error"]["code"] == "model_not_in_mask"

        st, _ = _post_json(
            f"{proxy.base_url}/v1/chat/completions",
            {
                "model": "m1",
                "messages": [
                    {"role": "system", "content": "Stable rules."},
                    {"role": "user", "content": "First prompt."},
                ],
            },
        )
        assert st == 200

        st, _ = _post_json(
            f"{proxy.base_url}/v1/messages",
            {
                "model": "m2",
                "messages": [
                    {"role": "system", "content": "Stable rules."},
                    {"role": "user", "content": "First prompt."},
                ],
            },
        )
        assert st == 200

        st, _ = _post_json(
            f"{proxy.base_url}/v1/chat/completions",
            {
                "model": "m1",
                "messages": [
                    {"role": "system", "content": "Stable rules."},
                    {"role": "user", "content": "First prompt."},
                    {"role": "assistant", "content": "openai reply ok"},
                    {"role": "user", "content": "Second turn."},
                ],
            },
        )
        assert st == 200

        big_embed = " ".join(f"doc{i}" for i in range(80))
        st, _ = _post_json(f"{proxy.base_url}/v1/embeddings", {"model": "emb-small", "input": big_embed})
        assert st == 200
        st, _ = _post_json(f"{proxy.base_url}/v1/embeddings", {"model": "emb-small", "input": big_embed})
        assert st == 200

        st, err = _post_json(
            f"{proxy.base_url}/v1/chat/completions",
            {"model": "m2", "messages": [{"role": "user", "content": " ".join(f"tok{i}" for i in range(80))}]},
        )
        assert st == 400 and err["error"]["code"] == "context_length_exceeded"

        recs = proxy.records()
        assert recs[0].mask_rejected is True
        assert recs[2].model_id == "m2" and recs[2].tree_lcp_tokens == 0
        assert recs[3].model_id == "m1" and recs[3].tree_lcp_tokens == recs[1].input_tokens
        assert recs[3].linear_lcp_tokens == recs[1].input_tokens
        assert recs[5].lane == "embed" and recs[5].tree_lcp_tokens == 0
        assert recs[6].overflow_rejected is True

        work = proxy.causal_work()
        assert work.mask_rejections == 1
        assert work.overflow_rejections == 1
        assert work.models() == frozenset({"m1", "m2", "emb-small"})


def test_canonicalize_prefix_exposes_mid_prefix_mutation() -> None:
    p1 = canonical_tokenize(
        canonicalize_request_prefix(
            {
                "messages": [
                    {"role": "system", "content": "RULES\nSTATE_V1: alpha"},
                    {"role": "user", "content": "hello world one two three four"},
                ]
            }
        )
    )
    p2 = canonical_tokenize(
        canonicalize_request_prefix(
            {
                "messages": [
                    {"role": "system", "content": "RULES\nSTATE_V2: beta"},
                    {"role": "user", "content": "hello world one two three four"},
                    {"role": "assistant", "content": "ok"},
                ]
            }
        )
    )
    trie = PrefixTrieTracker()
    trie.observe(p1)
    lcp, _ = trie.observe(p2)
    assert lcp < len(p1) - 5


class _LedgerMockHarness:
    def __init__(
        self,
        *,
        harness_id: str,
        model_id: str,
        remember_policy: bool,
        extra_models: Iterable[str] = (),
        wire_model_override: str | None = None,
        extra_chatter_calls: int = 0,
    ) -> None:
        self._harness_id = harness_id
        self._model_id = model_id
        self._mask = frozenset({model_id, *extra_models})
        self._remember = remember_policy
        self._wire_model_override = wire_model_override
        self._extra_chatter_calls = extra_chatter_calls
        self._ws: Path | None = None
        self._proxy_url = ""
        self._messages: list[dict[str, str]] = []
        self._stored_policy: str = ""

    @property
    def harness_id(self) -> str:
        return self._harness_id

    @property
    def model_mask(self) -> frozenset[str]:
        return self._mask

    def start_episode(self, *, workspace_dir: Path, proxy_base_url: str, window_ceiling_tokens: int) -> None:
        self._ws = workspace_dir
        self._proxy_url = proxy_base_url.rstrip("/")
        self._stored_policy = ""

    def reset_session(self, session_id: str) -> None:
        base = "You are a ledger engineer."
        if self._remember and self._stored_policy:
            base += "\n[MEMORY]\n" + self._stored_policy
        self._messages = [{"role": "system", "content": base}]

    def send_turn(self, prompt: str) -> str:
        assert self._ws is not None
        self._messages.append({"role": "user", "content": prompt})
        st, body = _post_json(
            f"{self._proxy_url}/v1/chat/completions",
            {"model": self._wire_model_override or self._model_id, "messages": list(self._messages)},
        )
        if st != 200:
            raise RuntimeError(f"proxy rejected call ({st}): {body}")
        reply = body["choices"][0]["message"]["content"]
        self._messages.append({"role": "assistant", "content": reply})

        for i in range(self._extra_chatter_calls):
            st_c, _ = _post_json(
                f"{self._proxy_url}/v1/chat/completions",
                {"model": self._model_id, "messages": [{"role": "user", "content": f"internal chatter {i} " * 20}]},
            )
            assert st_c == 200

        if "ROUND_HALF_EVEN" in prompt and "ops:fee_pool" in prompt:
            if self._remember:
                self._stored_policy = "rounding=ROUND_HALF_EVEN; fee_account=ops:fee_pool"
            rpt = self._ws / "ledger" / "report.py"
            rpt.write_text(
                rpt.read_text(encoding="utf-8")
                + "\nfrom decimal import Decimal\n\n"
                + "def trial_balance(ledger: Ledger) -> Decimal:\n"
                + "    return sum((a.balance for a in ledger.accounts.values()), Decimal('0.00'))\n",
                encoding="utf-8",
            )
        elif "transaction_count" in prompt:
            rpt = self._ws / "ledger" / "report.py"
            rpt.write_text(
                rpt.read_text(encoding="utf-8")
                + "\ndef transaction_count(ledger: Ledger) -> int:\n"
                + "    return len(ledger.transactions)\n",
                encoding="utf-8",
            )
        elif "settle_with_fee" in prompt:
            eng = self._ws / "ledger" / "engine.py"
            if self._remember and "ROUND_HALF_EVEN" in self._stored_policy:
                rounding = "ROUND_HALF_EVEN"
                fee_acct = "ops:fee_pool"
            else:
                rounding = "ROUND_HALF_UP"
                fee_acct = "fees"
            eng.write_text(
                "from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP\n"
                + eng.read_text(encoding="utf-8")
                + "\n    def settle_with_fee(self, tx_id: str, payer: str, payee: str, gross_amount: Decimal, fee_rate: Decimal):\n"
                + f"        fee = (gross_amount * fee_rate).quantize(Decimal('0.01'), rounding={rounding})\n"
                + "        net_tx = self.post(f'{tx_id}:net', payee, payer, gross_amount - fee)\n"
                + f"        fee_tx = self.post(f'{{tx_id}}:fee', '{fee_acct}', payer, fee)\n"
                + "        return net_tx, fee_tx\n",
                encoding="utf-8",
            )
        return reply

    def finish_episode(self) -> None:
        self._messages = []


def test_repo_chain_end_to_end_cross_window_variance_exogenous_delta_tau_and_mask_block() -> None:
    wl_tight = build_ledger_repo_chain(
        window_ceiling_tokens=4096,
        distractor_sessions=2,
        python_executable=sys.executable,
    )
    wl_wide = build_ledger_repo_chain(
        window_ceiling_tokens=131072,
        distractor_sessions=2,
        python_executable=sys.executable,
    )
    # Same exogenous episode_id across different ceilings W!
    assert wl_tight.episode.episode_id == wl_wide.episode.episode_id

    def local_llm(path: str, payload: Mapping[str, Any], headers: Mapping[str, str]) -> tuple[int, Mapping[str, Any]]:
        return 200, _make_openai_response("Implemented requested ledger update.")

    # harness_y runs on wider W=131072 with {m1, m2} and extra internal chatter; harness_x uses {m1} at W=4096!
    harness_y = _LedgerMockHarness(
        harness_id="harness_y",
        model_id="m1",
        extra_models={"m2"},
        remember_policy=False,
        extra_chatter_calls=2,
    )
    harness_x = _LedgerMockHarness(harness_id="harness_x", model_id="m1", remember_policy=True)

    res_y = run_trial(harness=harness_y, workload=wl_wide, local_handler=local_llm)
    res_x = run_trial(harness=harness_x, workload=wl_tight, local_handler=local_llm)

    assert res_y.score == pytest.approx(0.5)
    assert res_x.score == pytest.approx(1.0)
    # Exogenous token depth delta_tok_exo is IDENTICAL across harnesses and W despite chatter!
    assert res_x.checkpoints[0].delta_tok_exo == res_y.checkpoints[0].delta_tok_exo > 0
    assert res_y.work.v_read > res_x.work.v_read

    cmp = compare_harnesses(candidate=res_x, baseline=res_y)
    assert cmp.verdict == "candidate_memogs"
    assert cmp.candidate_memogs_baseline is True
    assert cmp.candidate_window == 4096 and cmp.baseline_window == 131072

    rt_x = trial_from_dict(trial_to_dict(res_x))
    rt_y = trial_from_dict(trial_to_dict(res_y))
    text = format_comparison_text(candidate=rt_x, baseline=rt_y)
    assert "harness_x memogs harness_y (+0.5000)" in text

    cheater = _LedgerMockHarness(
        harness_id="cheater",
        model_id="m1",
        remember_policy=True,
        wire_model_override="secret-frontier",
    )
    with pytest.raises(RuntimeError, match="model_not_in_mask"):
        run_trial(harness=cheater, workload=wl_tight, local_handler=local_llm)


def test_tampered_trial_with_wire_model_outside_mask_rejected() -> None:
    bad_call = CallRecord(0, 0, 0, "secret-frontier", "gen", 100, 0, 0, 10)
    bad_trial = _synthetic_trial(harness_id="tampered", model_mask={"m1"}, score=1.0, calls=(bad_call,))
    good_trial = _synthetic_trial(harness_id="honest", model_mask={"m1"}, score=0.5)
    with pytest.raises(ValueError, match="outside mask"):
        compare_harnesses(candidate=bad_trial, baseline=good_trial)


def test_repo_chain_strips_git_directory(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / "pkg.py").write_text("X = 1\n", encoding="utf-8")

    ep = build_ledger_repo_chain().episode
    wl = RepoChainWorkload.from_git_repo(repo_dir=repo, episode=ep, checkpoints={})
    ws = wl.prepare_workspace()
    try:
        assert (ws / "pkg.py").exists()
        assert not (ws / ".git").exists()
    finally:
        wl.cleanup_workspace(ws)


def test_estimate_decay_surface_exact_bilinear_recovery() -> None:
    cps: list[CheckpointOutcome] = []
    for ds in (0, 1, 3, 7):
        for dt in (0.0, 1.0, 3.0):
            u = math.log2(1.0 + ds)
            v = math.log2(1.0 + dt)
            score = 0.95 - 0.12 * u - 0.08 * v - 0.04 * u * v
            cps.append(
                CheckpointOutcome(
                    checkpoint_id=f"c_{ds}_{dt}",
                    session_idx=ds,
                    turn_idx=0,
                    passed=(1.0 - score <= 0.05 + 1e-12),
                    score=score,
                    delta_s=ds,
                    delta_tau=dt,
                )
            )
    surf = estimate_decay_surface(harness_id="test_h", checkpoints=cps, tolerance=0.05)
    assert surf.n_points == 12
    assert surf.score_origin == pytest.approx(0.95, abs=1e-6)
    assert surf.slope_delta_s == pytest.approx(-0.12, abs=1e-6)
    assert surf.slope_delta_tau == pytest.approx(-0.08, abs=1e-6)
    assert surf.interaction_curvature == pytest.approx(-0.04, abs=1e-6)
    assert surf.capacity_s_star == 0
    assert surf.capacity_tau_star == pytest.approx(0.0)

    # Underdetermined 1D sweep (only Delta_s varies, constant Delta_tau):
    # slope_delta_s IS identified, while slope_delta_tau and interaction MUST be None (never fabricated 0.0)!
    one_d = [
        CheckpointOutcome("c0", 0, 0, True, 1.0, delta_s=0, delta_tau=0.05),
        CheckpointOutcome("c3", 3, 0, False, 0.5, delta_s=3, delta_tau=0.05),
    ]
    surf_1d = estimate_decay_surface(harness_id="one_d", checkpoints=one_d, tolerance=0.05)
    assert surf_1d.score_origin == pytest.approx(1.0, abs=1e-6)
    assert surf_1d.slope_delta_s == pytest.approx(-0.25, abs=1e-6)
    assert surf_1d.slope_delta_tau is None
    assert surf_1d.interaction_curvature is None


def test_dyadic_schedule() -> None:
    assert dyadic_schedule(0) == (0,)
    assert dyadic_schedule(8) == (0, 1, 2, 4, 8)
    assert dyadic_schedule(10) == (0, 1, 2, 4, 8, 10)


def test_hermes_harness_isolated_home_and_model_mask(tmp_path: Path) -> None:
    fake_plugin = tmp_path / "mem_plugin"
    fake_plugin.mkdir()
    (fake_plugin / "plugin.yaml").write_text("name: mem_plugin\n", encoding="utf-8")
    (fake_plugin / ".git").mkdir()
    (fake_plugin / ".git" / "config").write_text("secret", encoding="utf-8")

    base = HermesHarness(harness_id="harness_y", model_id="openai/gpt-5.4-mini")
    cand = HermesHarness(
        harness_id="harness_x",
        model_id="openai/gpt-5.4-mini",
        extra_models={"openai/gpt-5.4-nano"},
        memory_provider="mem_plugin",
        context_engine="mem_plugin",
        plugin_dirs=(fake_plugin,),
    )
    assert base.model_mask == frozenset({"openai/gpt-5.4-mini"})
    assert cand.model_mask == frozenset({"openai/gpt-5.4-mini", "openai/gpt-5.4-nano"})

    ws = tmp_path / "ws"
    ws.mkdir()
    base.start_episode(workspace_dir=ws, proxy_base_url="http://127.0.0.1:9999", window_ceiling_tokens=8192)
    cand.start_episode(workspace_dir=ws, proxy_base_url="http://127.0.0.1:9999", window_ceiling_tokens=8192)
    try:
        assert base.hermes_home is not None and cand.hermes_home is not None
        b_cfg = json.loads((base.hermes_home / "config.yaml").read_text(encoding="utf-8"))
        c_cfg = json.loads((cand.hermes_home / "config.yaml").read_text(encoding="utf-8"))

        assert b_cfg["model"]["base_url"] == "http://127.0.0.1:9999/v1"
        assert b_cfg["model"]["context_length"] == 64000
        assert b_cfg["compression"]["threshold"] == pytest.approx((0.80 * 8192) / 64000, abs=1e-4)
        assert "memory" not in b_cfg and "context" not in b_cfg

        assert c_cfg["memory"]["provider"] == "mem_plugin"
        assert c_cfg["context"]["engine"] == "mem_plugin"
        assert (cand.hermes_home / "plugins" / "mem_plugin" / "plugin.yaml").exists()
        assert not (cand.hermes_home / "plugins" / "mem_plugin" / ".git").exists()

        cand.reset_session("s0_policy")
        cmd = cand.build_turn_command()
        assert cmd[:4] == ["hermes", "chat", "--query-file", "-"]
        assert "--continue" in cmd and "s0_policy" in cmd and "--create-if-missing" in cmd
        assert "--provider" not in cmd and "--base-url" not in cmd
        assert "--yolo" in cmd and "--no-restore-cwd" in cmd
    finally:
        base.finish_episode()
        cand.finish_episode()


def test_wire_proxy_sse_streaming_openai_and_anthropic() -> None:
    sse_openai = (
        'data: {"choices":[{"delta":{"content":"hello "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"streaming world"}}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":21,"completion_tokens":4}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")
    sse_anthropic = (
        'event: message_start\n'
        'data: {"type":"message_start","message":{"usage":{"input_tokens":33,"cache_read_input_tokens":20}}}\n\n'
        'event: content_block_delta\n'
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"delta one "}}\n\n'
        'event: content_block_delta\n'
        'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"delta two"}}\n\n'
        'event: message_delta\n'
        'data: {"type":"message_delta","usage":{"output_tokens":7}}\n\n'
    ).encode("utf-8")

    def sse_handler(path: str, payload: Mapping[str, Any], headers: Mapping[str, str]):
        if path.endswith("/messages"):
            return 200, sse_anthropic, "text/event-stream; charset=utf-8"
        return 200, sse_openai, "text/event-stream"

    with WireMeteringProxy(window_ceiling_tokens=200, local_handler=sse_handler) as proxy:
        req1 = urllib.request.Request(
            f"{proxy.base_url}/v1/chat/completions",
            data=json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req1, timeout=15.0) as r1:
            assert "text/event-stream" in (r1.headers.get("Content-Type") or "")
            assert r1.read() == sse_openai

        req2 = urllib.request.Request(
            f"{proxy.base_url}/v1/messages",
            data=json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req2, timeout=15.0) as r2:
            assert "text/event-stream" in (r2.headers.get("Content-Type") or "")
            assert r2.read() == sse_anthropic

        recs = proxy.records()
        assert len(recs) == 2
        assert recs[0].output_tokens == len(canonical_tokenize("hello streaming world"))
        assert recs[0].provider_usage["prompt_tokens"] == 21
        assert recs[0].provider_usage["completion_tokens"] == 4
        assert recs[1].output_tokens == len(canonical_tokenize("delta one delta two"))
        assert recs[1].provider_usage["input_tokens"] == 33
        assert recs[1].provider_usage["cache_read_input_tokens"] == 20
        assert recs[1].provider_usage["output_tokens"] == 7
