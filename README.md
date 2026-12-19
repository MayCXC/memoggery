# memoggery

Compare agent memory harnesses on identical episodes using wire-metered model masks, context ceilings, and executable verifiers.

```text
memog | episode=ledger_chain_d2
  result: harness_x memogs harness_y (+0.5000) | pareto=True
  harness_x          score=1.0000  mask={m1}      W=4096
  harness_y          score=0.5000  mask={m1, m2}  W=131072
  wire work by model (X vs Y):
    m1: X=(read=2500, churn=1500, gen=200, M=2, reuse=0.400) vs Y=(read=4200, churn=3100, gen=300, M=4, reuse=0.262) | V_read=0.595x  V_churn=0.484x  V_gen=0.667x  M=0.500x
    m2: X=(read=0, churn=0, gen=0, M=0, reuse=0.000) vs Y=(read=500, churn=500, gen=50, M=1, reuse=0.000) | V_read=0.000x  V_churn=0.000x  V_gen=0.000x  M=0.000x
  regimes (lambda=0.1):
    stateless    uncalibrated (uncalibrated_models=['m1', 'm2'])
    prefix_kv    uncalibrated (uncalibrated_models=['m1', 'm2'])
    write_kv     uncalibrated (uncalibrated_models=['m1', 'm2'])
    ssm_linear   uncalibrated (uncalibrated_models=['m1', 'm2'])
  decay (harness_x): s0=1.000  dS/dlog2(1+Ds)=+0.0000  dS/dlog2(1+Dtau)=+0.0000  s*=3
  decay (harness_y): s0=1.000  dS/dlog2(1+Ds)=-0.2500  dS/dlog2(1+Dtau)=+0.0000  s*=0

memog frontier (1/2 unmogged):
  harness_x            score=1.0000  mask={m1}  W=4096
```

## Comparison Rule

Each trial records an executable score $`\mathrm{score}(H) \in [0, 1]`$ and input specification $`\mathrm{Spec}(H) = (M(H), W_{\mathrm{eff}}(H), C_{\mathrm{off}}(H))`$:

- $`M(H)`$: wire-enforced set of accessible models (`model_mask`).
- $`W_{\mathrm{eff}}(H)`$: active context window ceiling in tokens ($`W = 0 \mapsto +\infty`$).
- $`C_{\mathrm{off}}(H)`$: declared compute outside the HTTP wire, if any.

Specifications are ordered componentwise: $`\mathrm{Spec}(X) \le \mathrm{Spec}(Y)`$ when $`M(X) \subseteq M(Y)`$, $`W_{\mathrm{eff}}(X) \le W_{\mathrm{eff}}(Y)`$, and $`C_{\mathrm{off}}(X) \le C_{\mathrm{off}}(Y)`$.

On the same episode $`E`$, harness $`X`$ **memogs** harness $`Y`$ when $`X`$ achieves at least the same score with no larger input specification, with strict improvement on score or specification:

```math
X \text{ memogs } Y \;\iff\; \mathrm{Spec}(X) \le \mathrm{Spec}(Y) \;\land\; \mathrm{score}(X) \ge \mathrm{score}(Y) \;\land\; \bigl(\mathrm{score}(X) > \mathrm{score}(Y) \;\lor\; \mathrm{Spec}(X) < \mathrm{Spec}(Y)\bigr)
```

| Condition | Verdict |
|---|---|
| $`X`$ memogs $`Y`$ | `candidate_memogs` |
| $`Y`$ memogs $`X`$ | `baseline_memogs` |
| $`\mathrm{Spec}(X) = \mathrm{Spec}(Y)`$ and $`\mathrm{score}(X) = \mathrm{score}(Y)`$ | `tie` |
| Otherwise (disjoint masks, or higher score with larger $`M`$ or $`W`$) | `incomparable` |

A trial's score applies to every environment $`(M', W')`$ with $`M(H) \subseteq M'`$ and $`W_{\mathrm{eff}}(H) \le W'_{\mathrm{eff}}`$. `memog frontier` returns all trials not memogged by any other trial on the same episode.

## Episodes

An episode is a 2D array of turns `X[0..S-1][0..T_s-1]` run against a workspace through two harness methods:

- `send_turn(prompt)`: run one turn inside the current session.
- `reset_session(session_id)`: clear working context while preserving persistent memory.

Checkpoints run deterministic verifiers (such as held-out `pytest` suites over `.git`-stripped repositories) and record scores at exogenous coordinates:

```math
(\Delta s,\; \Delta\tau) \;=\; \left(\, s_q - s_0,\;\; \frac{\mathrm{Tok}_{\mathrm{exo}}(s_q, t_q)}{W} \,\right)
```

where $`s_q - s_0`$ is the number of session resets since the dependency session and $`\mathrm{Tok}_{\mathrm{exo}}`$ counts episode prompt tokens in session $`s_q`$ ($`\Delta\tau = 0`$ when $`W = +\infty`$). `estimate_decay_surface` fits:

```math
\mathrm{score}(\Delta s, \Delta\tau) \;=\; s_0 + g_s \log_2(1+\Delta s) + g_\tau \log_2(1+\Delta\tau) + c \log_2(1+\Delta s)\log_2(1+\Delta\tau)
```

and reports empirical capacity boundaries $`(s^*, \tau^*)`$ at tolerance $`\varepsilon`$.

## Wire Metering

All OpenAI, Anthropic, and Gemini calls (JSON and SSE streaming) pass through `WireMeteringProxy`:

- Calls to models outside `model_mask` return HTTP `403 model_not_in_mask`.
- Generative calls exceeding ceiling $`W`$ return HTTP `400 context_length_exceeded`.
- Prefix reuse $`P_i = \max_{j < i,\, m_j = m_i} \mathrm{LCP}(x_j, x_i)`$ is tracked in an isolated prefix trie per generative model $`m`$ (embedding calls carry $`P_i = 0`$).

Per-model work is aggregated as:

```math
v_m \;=\; \left(\, V_{\mathrm{read},m},\; V_{\mathrm{churn},m},\; V_{\mathrm{gen},m},\; M_m \,\right) \;=\; \left(\, \sum_{i \in m} |x_i|,\; \sum_{i \in m} (|x_i| - P_i),\; \sum_{i \in m} |y_i|,\; \#\mathrm{calls}_m \,\right)
```

Comparisons report:

- `strict_pareto_dominates`: true when $`(\mathrm{Spec}(X), v(X)) \le (\mathrm{Spec}(Y), v(Y))`$ across every model $`m`$ and $`\mathrm{score}(X) \ge \mathrm{score}(Y)`$ (at least one strict).
- `memory_lift`: $`\mathrm{score}(X) - \mathrm{score}(\mathrm{stateless})`$ when $`\mathrm{Spec}(X) \le \mathrm{Spec}(\mathrm{stateless})`$.
- `by_model_ratios` and regime projections (`stateless`, `prefix_kv`, `write_kv`, `ssm_linear`):

```math
\Phi_A(H) \;=\; \sum_{m} s_m\,\Phi_A(v_m(H))
```

Single-model runs cancel $`s_m`$. Multi-model runs accept `--model-scale m=s_m` per observed model or report `uncalibrated` alongside exact per-model vectors.

## Install and CLI

```bash
pip install -e ".[dev]"
pytest -q
```

```bash
memog compare --candidate cand.json --baseline base.json [--stateless stateless.json] [--model-scale m1=1.0 --model-scale m2=0.1]
memog frontier trial1.json trial2.json trial3.json
memog proxy --upstream https://api.example.com --window 8192 --allow-model openai/gpt-5.4-mini
memog run-hermes-pair \
  --upstream https://openrouter.ai/api \
  --model openai/gpt-5.4-mini \
  --window 8192 \
  --distractors 2 \
  --candidate-id harness_x \
  --memory-provider custom_mem \
  --context-engine custom_ctx \
  --plugin-dir /path/to/plugin \
  --out-dir ./results/run1
```
