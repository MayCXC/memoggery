# memoggery

Evaluation and comparison of agent memory harnesses on identical episodes via function variance.

Every harness trial is typed as a map from **contravariant capability requirements** to **covariant verified score**:

```math
H : \mathrm{Cap}(H) = \left(M(H),\; W_{\mathrm{eff}}(H),\; C_{\mathrm{off}}(H)\right) \;\longrightarrow\; \mathrm{score}(H) \in [0, 1]
```

where $`M(H)`$ is the wire-enforced model mask (the set of models $`H`$ has access to), $`W_{\mathrm{eff}}(H)`$ is the active context ceiling ($`W_{\mathrm{eff}}(0) = +\infty`$), and $`C_{\mathrm{off}}(H)`$ is declared off-wire compute. Requirements are ordered productwise by $`(\subseteq,\; \le,\; \le)`$: demanding fewer models or a tighter context window means running in a superset of deployment environments.

On the exact same episode $`E`$, harness $`X`$ **memogs** harness $`Y`$ iff $`X`$ strictly extends $`Y`$ under function variance:

```math
X \text{ memogs } Y \;\iff\; \mathrm{Cap}(X) \le \mathrm{Cap}(Y) \;\land\; \mathrm{score}(X) \ge \mathrm{score}(Y) \;\land\; \left(\mathrm{score}(X) > \mathrm{score}(Y) \;\lor\; \mathrm{Cap}(X) < \mathrm{Cap}(Y)\right)
```

- Equal $`(M, W)`$ and strictly higher score: $`X`$ memogs $`Y`$.
- Strict subset of models ($`M(X) \subset M(Y)`$) or strictly tighter ceiling ($`W_{\mathrm{eff}}(X) < W_{\mathrm{eff}}(Y)`$) with $`\mathrm{score}(X) \ge \mathrm{score}(Y)`$: $`X`$ memogs $`Y`$.
- Disjoint masks, or higher score obtained only via extra models or a larger context ceiling: incomparable.

A trial's score distributes upward to every environment $`(M', W')`$ satisfying $`M(X) \subseteq M'`$ and $`W_{\mathrm{eff}}(X) \le W'_{\mathrm{eff}}`$; the unmogged frontier consists of all maximal trials on this lattice.

## Evaluation Model

An episode is a 2D array of turns `X[0..S-1][0..T_s-1]` executed over a persistent workspace through two harness operators:

- `send_turn(prompt)` ($`T_t`$): executes one turn inside the active session under proxy-enforced ceiling $`W`$.
- `reset_session(session_id)` ($`R_s`$): resets working context while keeping the harness's persistent store intact.

Each verifier checkpoint at $`(s_q, t_q)`$ with dependency session $`s_0`$ records a deterministic score in $`[0, 1]`$ at exogenous coordinate:

```math
(\Delta s,\; \Delta\tau) \;=\; \left(\, s_q - s_0,\;\; \frac{\mathrm{Tok}_{\mathrm{exo}}(s_q, t_q)}{W} \,\right)
```

where $`\mathrm{Tok}_{\mathrm{exo}}(s_q, t_q)`$ counts only exogenous episode prompt tokens (invariant across harnesses and $`W`$; $`\Delta\tau = 0`$ when $`W = +\infty`$). Score decay across resets and window pressure is summarized by fitting:

```math
\mathrm{score}(\Delta s, \Delta\tau) \;=\; s_0 + g_s \log_2(1+\Delta s) + g_\tau \log_2(1+\Delta\tau) + c \log_2(1+\Delta s)\log_2(1+\Delta\tau)
```

together with empirical capacity boundaries $`(s^*, \tau^*)`$ at tolerance $`\varepsilon`$.

## Wire Metering

All inference traffic routes through `WireMeteringProxy`:

- Requests naming a model outside the harness's `model_mask` are rejected on the wire (HTTP `403 model_not_in_mask`).
- Every generative call obeys active context ceiling $`W`$ (HTTP `400 context_length_exceeded`).
- Prefix reuse $`P_i = \max_{j < i,\, m_j = m_i} \mathrm{LCP}(x_j, x_i)`$ is tracked in an isolated prefix trie per generative model $`m`$ (embedding calls carry zero prefix reuse).
- Work lives in the model-indexed product space:

```math
v_m \;=\; \left(\, V_{\mathrm{read},m},\; V_{\mathrm{churn},m},\; V_{\mathrm{gen},m},\; M_m \,\right), \qquad v \;=\; \bigoplus_{m} v_m
```

Results report:

- `verdict`: `candidate_memogs`, `baseline_memogs`, `tie`, or `incomparable`
- `memory_lift`: $`\mathrm{score}(X) - \mathrm{score}(\mathrm{stateless})`$ when $`\mathrm{Cap}(X) \le \mathrm{Cap}(\mathrm{stateless})`$
- `strict_pareto_dominates`: strict function-variance dominance at the work-inclusive spec $`(\mathrm{Cap}(H), v(H)) \to \mathrm{score}(H)`$
- `by_model_ratios` and scale-weighted regime projections (`stateless`, `prefix_kv`, `write_kv`, `ssm_linear`):

```math
\Phi_A(X) \;=\; \sum_{m} s_m\,\Phi_A(v_m(X))
```

Single-model comparisons cancel $`s_m`$ identically; multi-model comparisons require explicit `--model-scale m=s_m` for every observed model or report `uncalibrated` alongside exact per-model vectors.

## CLI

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
