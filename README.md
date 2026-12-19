# memoggery

Evaluation and model-mask comparison of agent memory harnesses on identical inputs.

Every harness trial runs with an explicit wire-enforced **model mask** $`M(X)`$ (the set of models the harness has access to). A trial's score distributes upward to every superset mask $`T \supseteq M(X)`$. Harness $`X`$ **memogs** harness $`Y`$ on identical episode $`E`$ and active context ceiling $`W`$ iff $`M(X)`$ is an improper subset of $`M(Y)`$ and $`X`$ scores strictly higher:

```math
X \text{ memogs } Y \;\iff\; M(X) \subseteq M(Y) \;\land\; \mathrm{score}(X) > \mathrm{score}(Y)
```

- Equal masks ($`M(X) = M(Y)`$) and higher score: $`X`$ memogs $`Y`$.
- Strict subset ($`M(X) \subset M(Y)`$) and higher score: $`X`$ memogs $`Y`$ without using $`Y`$'s extra models.
- Disjoint masks or higher score only via a model outside $`M(Y)`$: incomparable (neither memogs the other).

On any mask $`T`$, the lattice score is $`\max\{\mathrm{score}(X) : M(X) \subseteq T\}`$, and the unmogged frontier consists of all trials not memogged by any other trial.

## Evaluation Model

An episode is a 2D array of turns `X[0..S-1][0..T_s-1]` executed over a persistent workspace through two harness operators:

- `send_turn(prompt)` ($`T_t`$): executes one turn inside the active session under proxy-enforced ceiling $`W`$.
- `reset_session(session_id)` ($`R_s`$): resets working context while keeping the harness's persistent store intact.

Each verifier checkpoint at $`(s_q, t_q)`$ with dependency session $`s_0`$ records a deterministic score in $`[0, 1]`$ at coordinate:

```math
(\Delta s,\; \Delta\tau) \;=\; \left(\, s_q - s_0,\;\; \frac{\mathrm{Tok}_{\mathrm{gen}}(s_q, t_q)}{W} \,\right)
```

Score decay across resets and context depth is summarized by fitting:

```math
\mathrm{score}(\Delta s, \Delta\tau) \;=\; s_0 + g_s \log_2(1+\Delta s) + g_\tau \log_2(1+\Delta\tau) + c \log_2(1+\Delta s)\log_2(1+\Delta\tau)
```

together with empirical capacity boundaries $`(s^*, \tau^*)`$ at tolerance $`\varepsilon`$.

## Wire Metering

All inference traffic routes through `WireMeteringProxy`:

- Any request naming a model outside the harness's `model_mask` is rejected on the wire (HTTP `403 model_not_in_mask`).
- Every generative call obeys active context ceiling $`W`$ (HTTP `400 context_length_exceeded`).
- Prefix reuse $`P_i = \max_{j < i,\, m_j = m_i} \mathrm{LCP}(x_j, x_i)`$ is tracked in an isolated prefix trie per generative model $`m`$ (embedding calls carry zero prefix reuse).
- Work is represented per model in the product space:

```math
v_m \;=\; \left(\, V_{\mathrm{read},m},\; V_{\mathrm{churn},m},\; V_{\mathrm{gen},m},\; M_m \,\right), \qquad v \;=\; \bigoplus_{m} v_m
```

Results report:

- `verdict`: `candidate_memogs`, `baseline_memogs`, `tie`, or `incomparable`
- `strict_pareto_dominates`: true iff $`X`$ memogs $`Y`$ and $`v_m(X) \le v_m(Y)`$ componentwise for every model $`m`$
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
