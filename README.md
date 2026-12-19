# memoggery

Benchmark agent memory harnesses on identical episodes by treating each trial as a map from contravariant resource requirements to a covariant verified score.

## How the Benchmark Works

Every trial runs a harness against a fixed exogenous workload and measures three things:

1. **Fixed workload** (episode $E$): A 2D sequence of turns `X[0..S-1][0..T_s-1]` executed against a workspace via `send_turn(prompt)` and `reset_session(session_id)`, with deterministic verifiers at scheduled checkpoints.
2. **Contravariant inputs** (what the harness requires and consumes — smaller is stronger):
   - **Capability envelope:** model access mask $M$ (ordered by $\subseteq$) and active context ceiling $W_{\mathrm{eff}}$ (ordered by $\le$, with $W = 0 \mapsto +\infty$).
   - **Metered work:** per-model wire work $v_m$ plus local host compute time and memory/store footprint $\mathrm{host} = (C_{\mathrm{compute}}, B_{\mathrm{mem}})$.
3. **Covariant output** (what the harness delivers — larger is stronger): a verified score in $[0, 1]$ on $E$.

### Ordering and Derived Metrics

Because a harness maps required resources to verified score, function variance directly gives the comparison order on a fixed episode $E$: a harness is stronger when it requires no more resources and delivers at least as high a score.

- **Memogging (`memog compare`):** Harness $X$ **memogs** harness $Y$ when $X$ matches or beats $Y$'s score while requiring a subset of $Y$'s models ($M(X) \subseteq M(Y)$) and no larger a context ceiling ($W_{\mathrm{eff}}(X) \le W_{\mathrm{eff}}(Y)$), with strict improvement on at least one of score, $M$, or $W_{\mathrm{eff}}$. Comparisons return `candidate_memogs`, `baseline_memogs`, `tie`, or `incomparable`.
- **Resource-inclusive dominance (`strict_pareto_dominates`):** Applies the same contravariant-input / covariant-output order with metered work included, requiring no more per-model wire work $\bigoplus_m v_m$ and no more host compute/memory $\mathrm{host}$.
- **Frontier (`memog frontier`):** The set of undominated trials on $E$.
- **Memory lift (`memory_lift`):** $\mathrm{score}(X) - \mathrm{score}(\mathrm{stateless})$, defined whenever $X$ stays within the stateless baseline's capability envelope ($M(X) \subseteq M(\mathrm{stateless})$ and $W_{\mathrm{eff}}(X) \le W_{\mathrm{eff}}(\mathrm{stateless})$).

## Wire Metering

All OpenAI, Anthropic, and Gemini inference calls (JSON and SSE streaming) route through `WireMeteringProxy`:

- Generative calls exceeding ceiling $W$ return HTTP `400 context_length_exceeded`.
- Every wire-observed model is recorded in $M$ and metered independently.
- Prefix reuse $P_i = \max_{j < i, m_j = m_i} \mathrm{LCP}(x_j, x_i)$ is tracked in an isolated prefix trie per generative model $m$ (embedding calls record $P_i = 0$).

For each model $m$, wire work is the 4-tuple:

$$
v_m = \left( \sum_{i \in m} |x_i|, \sum_{i \in m} (|x_i| - P_i), \sum_{i \in m} |y_i|, \mathrm{calls}_m \right)
$$

## Episodes and Sweeps

Checkpoints run deterministic verifiers (e.g., held-out `pytest` suites over `.git`-stripped repositories) at exogenous coordinates:

$$
(\Delta s, \Delta\tau) = \left( s_q - s_0, \frac{\mathrm{Tok}_{\mathrm{exo}}(s_q, t_q)}{W} \right)
$$

where $s_q - s_0$ is the reset distance from the dependency session and $\mathrm{Tok}_{\mathrm{exo}}$ counts episode prompt tokens ($\Delta\tau = 0$ when $W = +\infty$).

Across multi-point sweeps, `memog decay` fits the full-rank identifiable terms of:

$$
\mathrm{score}(\Delta s, \Delta\tau) = s_0 + g_s \log_2(1 + \Delta s) + g_\tau \log_2(1 + \Delta\tau) + c \log_2(1 + \Delta s)\log_2(1 + \Delta\tau)
$$

returning `None` (`n/a`) for any unvaried axis, alongside capacity boundaries $(s^{\ast}, \tau^{\ast})$.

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
