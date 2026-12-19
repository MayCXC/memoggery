# memoggery

Compare agent memory harnesses on identical episodes via function variance.

## Comparison Order

On a fixed episode $`E`$, a harness trial is a map from **contravariant resource inputs** to **covariant verified score**:

```math
H : \mathrm{In}(H) \;\longrightarrow\; \mathrm{score}(H) \in [0, 1]
```

Capability inputs are $`\mathrm{In}(H) = (M(H),\, W_{\mathrm{eff}}(H))`$:

- $`M(H)`$: model mask (set of models accessible to or called by $`H`$), ordered by $`\subseteq`$.
- $`W_{\mathrm{eff}}(H)`$: active context ceiling ($`W = 0 \mapsto +\infty`$), ordered by $`\le`$.

Function subtyping orders trials contravariantly on inputs and covariantly on score:

```math
X \preceq Y \;\iff\; \mathrm{In}(X) \le \mathrm{In}(Y) \;\land\; \mathrm{score}(X) \ge \mathrm{score}(Y)
```

Harness $`X`$ **memogs** harness $`Y`$ when $`X`$ strictly subtypes $`Y`$:

```math
X \prec Y \;\iff\; X \preceq Y \;\land\; Y \npreceq X
```

| Relation | Verdict |
|---|---|
| $`X \prec Y`$ | `candidate_memogs` |
| $`Y \prec X`$ | `baseline_memogs` |
| $`X \preceq Y \land Y \preceq X`$ | `tie` |
| $`X \npreceq Y \land Y \npreceq X`$ | `incomparable` |

The same strict order $`\prec`$ gives:

- **Resource-inclusive dominance (`strict_pareto_dominates`)**: replacing $`\mathrm{In}(H)`$ with $`(M(H),\, W_{\mathrm{eff}}(H),\, \bigoplus_m v_m(H),\, \mathrm{host}(H))`$, where $`\mathrm{host}(H) = (C_{\mathrm{compute}},\, B_{\mathrm{mem}})`$ records local compute time and memory/store footprint.
- **Lattice frontier (`memog frontier`)**: maximal trials under $`\prec`$ on the same episode.
- **Memory lift (`memory_lift`)**: $`\mathrm{score}(X) - \mathrm{score}(\mathrm{stateless})`$ whenever $`\mathrm{In}(X) \le \mathrm{In}(\mathrm{stateless})`$.

## Wire Metering

All OpenAI, Anthropic, and Gemini inference calls (JSON and SSE streaming) route through `WireMeteringProxy`:

- Generative calls exceeding ceiling $`W`$ return HTTP `400 context_length_exceeded`.
- Every wire-observed model is recorded into $`M(H)`$ and metered independently.
- Prefix reuse $`P_i = \max_{j < i,\, m_j = m_i} \mathrm{LCP}(x_j, x_i)`$ is tracked in an isolated prefix trie per generative model $`m`$ (embedding calls record $`P_i = 0`$).

```math
v_m \;=\; \left(\, \sum_{i \in m} |x_i|,\;\; \sum_{i \in m} (|x_i| - P_i),\;\; \sum_{i \in m} |y_i|,\;\; \#\mathrm{calls}_m \,\right)
```

## Episodes and Sweeps

An episode is a 2D array of turns `X[0..S-1][0..T_s-1]` executed against a workspace through two harness operators: `send_turn(prompt)` and `reset_session(session_id)`. Checkpoints run deterministic verifiers (e.g., held-out `pytest` suites over `.git`-stripped repositories) at exogenous coordinates:

```math
(\Delta s,\; \Delta\tau) \;=\; \left(\, s_q - s_0,\;\; \frac{\mathrm{Tok}_{\mathrm{exo}}(s_q, t_q)}{W} \,\right)
```

where $`s_q - s_0`$ is the reset distance from the dependency session and $`\mathrm{Tok}_{\mathrm{exo}}`$ counts episode prompt tokens ($`\Delta\tau = 0`$ when $`W = +\infty`$). Across multi-point sweeps, `memog decay` fits full-rank identifiable terms of:

```math
\mathrm{score}(\Delta s, \Delta\tau) \;=\; s_0 + g_s \log_2(1+\Delta s) + g_\tau \log_2(1+\Delta\tau) + c \log_2(1+\Delta s)\log_2(1+\Delta\tau)
```

returning `None` (`n/a`) for any unvaried axis, alongside capacity boundaries $`(s^*, \tau^*)`$.

## Install and CLI

```bash
pip install -e ".[dev]"
pytest -q
```

```bash
memog run --harness stateless --upstream https://api.example.com --model MODEL --window 8192 --out trial_a.json
memog run --harness pkg.mod:make_harness --harness-opt key=value --upstream https://api.example.com --model MODEL --window 8192 --out trial_b.json
memog compare --candidate trial_b.json --baseline trial_a.json [--stateless stateless.json]
memog frontier trial_a.json trial_b.json trial_c.json
memog decay sweep_d0.json sweep_d1.json sweep_d2.json sweep_d4.json
memog proxy --upstream https://api.example.com --window 8192
```
