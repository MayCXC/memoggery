# memoggery

Compare agent memory harnesses on identical episodes.

## Benchmark Order

On a fixed episode $E$, each trial is ordered in the product $\mathrm{In}^{\mathrm{op}} \times [0, 1]$, where $\mathrm{In}$ is the harness's required resources and $[0, 1]$ is its verified score on $E$:

- **Capability inputs:** model access mask $M$ (ordered by $\subseteq$) and active context ceiling $W_{\mathrm{eff}}$ (ordered by $\le$, with $W = 0 \mapsto +\infty$).
- **Metered work:** per-model wire work $\bigoplus_m v_m$ and local host compute/memory $\mathrm{host} = (C_{\mathrm{compute}}, B_{\mathrm{mem}})$.
- **Score:** verified score in $[0, 1]$ on $E$.

All benchmark comparisons follow directly from this order:

- **Memogging (`memog compare`):** $X > Y$ in $(M, W_{\mathrm{eff}})^{\mathrm{op}} \times [0, 1]$. Comparisons return `candidate_memogs`, `baseline_memogs`, `tie`, or `incomparable`.
- **Resource-inclusive dominance (`strict_pareto_dominates`):** $X > Y$ in $(M, W_{\mathrm{eff}}, \bigoplus_m v_m, \mathrm{host})^{\mathrm{op}} \times [0, 1]$.
- **Frontier (`memog frontier`):** maximal trials on $E$.
- **Memory lift (`memory_lift`):** $\mathrm{score}(X) - \mathrm{score}(\mathrm{stateless})$ whenever $(M(X), W_{\mathrm{eff}}(X)) \le (M(\mathrm{stateless}), W_{\mathrm{eff}}(\mathrm{stateless}))$.

## Wire Metering

All OpenAI, Anthropic, and Gemini inference calls (JSON and SSE streaming) route through `WireMeteringProxy`:

- Generative calls exceeding ceiling $W$ return HTTP `400 context_length_exceeded`.
- Every wire-observed model is recorded in $M$ and metered independently.
- Prefix reuse $P_i = \max_{j < i, m_j = m_i} \mathrm{LCP}(x_j, x_i)$ is tracked in an isolated prefix trie per generative model $m$ (embedding calls record $P_i = 0$).

For each model $m$, wire work is:

$$
v_m = \left(\sum_{i \in m} |x_i|, \sum_{i \in m} (|x_i| - P_i), \sum_{i \in m} |y_i|, \mathrm{calls}_m\right)
$$

## Episodes and Sweeps

An episode $E$ is a 2D array of turns `X[0..S-1][0..T_s-1]` executed against a workspace via `send_turn(prompt)` and `reset_session(session_id)`. Checkpoints run deterministic verifiers (e.g., held-out `pytest` suites over `.git`-stripped repositories) at exogenous coordinates:

$$
(\Delta s, \Delta\tau) = \left(s_q - s_0, \frac{\mathrm{Tok}_{\mathrm{exo}}(s_q, t_q)}{W}\right)
$$

where $s_q - s_0$ is the reset distance from the dependency session and $\mathrm{Tok}_{\mathrm{exo}}$ counts episode prompt tokens ($\Delta\tau = 0$ when $W = +\infty$). Across multi-point sweeps, `memog decay` fits the full-rank identifiable terms of:

$$
\mathrm{score}(\Delta s, \Delta\tau) = s_0 + g_s \log_2(1+\Delta s) + g_\tau \log_2(1+\Delta\tau) + c \log_2(1+\Delta s)\log_2(1+\Delta\tau)
$$

returning `None` (`n/a`) for any unvaried axis, alongside capacity boundaries $(s^*, \tau^*)$.

## Install and CLI

```bash
pip install -e ".[dev]"
pytest -q
