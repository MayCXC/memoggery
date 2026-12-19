# memoggery

Compare agent memory harnesses on identical episodes.

## Order

On a fixed episode $E$, a trial is ordered in $\mathrm{In}^{\mathrm{op}} \times [0, 1]$, where $\mathrm{In} = (M, W_{\mathrm{eff}}, \bigoplus_m v_m, \mathrm{host})$ combines the model access mask $M$ (ordered by $\subseteq$), active context ceiling $W_{\mathrm{eff}}$ (ordered by $\le$, with $W = 0 \mapsto +\infty$), per-model wire work $\bigoplus_m v_m$, and local host compute/memory $\mathrm{host} = (C_{\mathrm{compute}}, B_{\mathrm{mem}})$, and $[0, 1]$ is the verified score on $E$:

$$
X \text{ memogs } Y \iff X > Y \text{ in } \left(M, W_{\mathrm{eff}}, \bigoplus_m v_m, \mathrm{host}\right)^{\mathrm{op}} \times [0, 1]
$$

The frontier on $E$ is the set of maximal trials under this order, and memory lift is $\mathrm{score}(X) - \mathrm{score}(\mathrm{stateless})$ whenever $(M(X), W_{\mathrm{eff}}(X)) \le (M(\mathrm{stateless}), W_{\mathrm{eff}}(\mathrm{stateless}))$.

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

where $s_q - s_0$ is the reset distance from the dependency session and $\mathrm{Tok}_{\mathrm{exo}}$ counts episode prompt tokens ($\Delta\tau = 0$ when $W = +\infty$). Across multi-point sweeps, decay analysis fits the full-rank identifiable terms of:

$$
\mathrm{score}(\Delta s, \Delta\tau) = s_0 + g_s \log_2(1+\Delta s) + g_\tau \log_2(1+\Delta\tau) + c \log_2(1+\Delta s)\log_2(1+\Delta\tau)
$$

returning `None` (`n/a`) for any unvaried axis, alongside capacity boundaries $(s^*, \tau^*)$.

## Install and CLI

```bash
pip install -e ".[dev]"
pytest -q
```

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
