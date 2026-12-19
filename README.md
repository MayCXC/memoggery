# memoggery

Compare agent memory harnesses on identical episodes using wire-enforced model masks, context ceilings, causal prefix work, and executable verifiers.

## Comparison Rule

Each trial runs a harness $`H`$ on an episode $`E`$ and records:

- **Input specification** $`\mathrm{Spec}(H) = (M(H), W_{\mathrm{eff}}(H), C_{\mathrm{off}}(H))`$: wire-enforced model mask $`M(H)`$, active context ceiling $`W_{\mathrm{eff}}(H)`$ ($`W = 0 \mapsto +\infty`$), and declared off-wire compute $`C_{\mathrm{off}}(H)`$.
- **Per-model wire work** $`v_m(H) = (V_{\mathrm{read},m}, V_{\mathrm{churn},m}, V_{\mathrm{gen},m}, M_m)`$ for every observed model $`m`$.
- **Executable score** $`\mathrm{score}(H) \in [0, 1]`$.

Specifications order componentwise: $`\mathrm{Spec}(X) \le \mathrm{Spec}(Y)`$ when $`M(X) \subseteq M(Y)`$, $`W_{\mathrm{eff}}(X) \le W_{\mathrm{eff}}(Y)`$, and $`C_{\mathrm{off}}(X) \le C_{\mathrm{off}}(Y)`$.

On the same episode $`E`$, harness $`X`$ **memogs** harness $`Y`$ when:

```math
\mathrm{Spec}(X) \le \mathrm{Spec}(Y) \;\land\; \mathrm{score}(X) \ge \mathrm{score}(Y) \;\land\; \bigl(\mathrm{score}(X) > \mathrm{score}(Y) \;\lor\; \mathrm{Spec}(X) < \mathrm{Spec}(Y)\bigr)
```

| Condition | Verdict |
|---|---|
| $`X`$ memogs $`Y`$ | `candidate_memogs` |
| $`Y`$ memogs $`X`$ | `baseline_memogs` |
| $`\mathrm{Spec}(X) = \mathrm{Spec}(Y)`$ and $`\mathrm{score}(X) = \mathrm{score}(Y)`$ | `tie` |
| Otherwise (disjoint masks, or higher score with larger $`M`$ or $`W`$) | `incomparable` |

- `strict_pareto_dominates`: true under the same rule over $`(\mathrm{Spec}(H), \bigoplus_m v_m(H)) \to \mathrm{score}(H)`$.
- `memory_lift`: $`\mathrm{score}(X) - \mathrm{score}(\mathrm{stateless})`$ when $`\mathrm{Spec}(X) \le \mathrm{Spec}(\mathrm{stateless})`$.
- `memog frontier`: all trials not memogged by any other trial on the same episode.

## Wire Metering

All OpenAI, Anthropic, and Gemini calls (JSON and SSE streaming) route through `WireMeteringProxy`:

- Requests naming a model outside `model_mask` return HTTP `403 model_not_in_mask`.
- Generative calls exceeding ceiling $`W`$ return HTTP `400 context_length_exceeded`.
- Prefix reuse $`P_i = \max_{j < i,\, m_j = m_i} \mathrm{LCP}(x_j, x_i)`$ is tracked in an isolated prefix trie per generative model $`m`$ (embedding calls record $`P_i = 0`$).

```math
v_m \;=\; \left(\, \sum_{i \in m} |x_i|,\;\; \sum_{i \in m} (|x_i| - P_i),\;\; \sum_{i \in m} |y_i|,\;\; \#\mathrm{calls}_m \,\right)
```

## Episodes and Sweeps

An episode is a 2D array of turns `X[0..S-1][0..T_s-1]` executed against a workspace via `send_turn(prompt)` and `reset_session(session_id)`. Checkpoints run deterministic verifiers (for example, held-out `pytest` suites over `.git`-stripped repositories) and record coordinates:

```math
(\Delta s,\; \Delta\tau) \;=\; \left(\, s_q - s_0,\;\; \frac{\mathrm{Tok}_{\mathrm{exo}}(s_q, t_q)}{W} \,\right)
```

where $`s_q - s_0`$ is the reset distance from the dependency session and $`\mathrm{Tok}_{\mathrm{exo}}`$ counts episode prompt tokens ($`\Delta\tau = 0`$ when $`W = +\infty`$). Across multi-point sweeps, `memog decay` fits identifiable terms of:

```math
\mathrm{score}(\Delta s, \Delta\tau) \;=\; s_0 + g_s \log_2(1+\Delta s) + g_\tau \log_2(1+\Delta\tau) + c \log_2(1+\Delta s)\log_2(1+\Delta\tau)
```

returning `None` (`n/a`) for any axis not varied by the sweep, alongside capacity boundaries $`(s^*, \tau^*)`$.

## Install and CLI

```bash
pip install -e ".[dev]"
pytest -q
```

```bash
memog compare --candidate cand.json --baseline base.json [--stateless stateless.json]
memog frontier trial1.json trial2.json trial3.json
memog decay sweep_d0.json sweep_d1.json sweep_d2.json sweep_d4.json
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
