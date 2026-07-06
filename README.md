# Replication Under Friction: A Monte Carlo Study of Delta-Hedging Error

A simulation of Black-Scholes delta-hedging that goes beyond pricing — it shows what happens *after* you sell an option and have to manage the risk. The central question: how much does rebalancing frequency matter, and can we measure it?

---

## The result in one chart

Hedging error (std dev of final P&L) across 5,000 simulated option lifecycles at 7 rebalancing frequencies:

| Strategy | Rebal/yr | Mean P&L | Std Dev |
|---|---|---|---|
| Daily | 252 | +$0.004 | $0.44 |
| Weekly | 50 | +$0.008 | $0.96 |
| Monthly | 12 | +$0.045 | $1.91 |
| Quarterly | 4 | +$0.068 | $3.26 |
| Never (static) | 1 | +$0.110 | $5.84 |

Mean P&L ≈ $0 regardless of frequency — the replication argument holds empirically. Std dev shrinks **13×** from static to daily hedging, following the theoretical σ/√N scaling with **R²=0.98**.

---

## What this demonstrates

Standard Black-Scholes implementations answer *what should this option cost?* This project answers the harder question: *now that I've sold it, how do I manage the risk?*

Three things this shows that a plain pricer doesn't:

- **Model understanding** — the replication argument, not just the formula
- **Numerical simulation** — GBM path generation via Euler–Maruyama discretization, Monte Carlo averaging
- **Risk intuition** — hedging error, the gamma-discretization link, and diminishing returns on rebalancing frequency

---

## Setup

```bash
git clone https://github.com/you/bs-hedging
cd bs-hedging
pip install numpy scipy matplotlib
python analysis.py
```

Runs in under 2 minutes. Saves 4 plots to `/plots`.

---

## Project structure

```
├── bs_pricer.py          # Black-Scholes price, delta, gamma, theta
├── simulate_paths.py     # GBM path simulation (vectorised, no path loop)
├── hedge_simulation.py   # Delta-hedging engine with configurable rebalancing
├── analysis.py           # All experiments and plots
└── plots/
    ├── pnl_histograms.png       # P&L distributions at 3 frequencies
    ├── std_vs_frequency.png     # Hedging error vs rebalancing frequency
    ├── example_delta_path.png   # Delta tracking on one example path
    └── gbm_sample_paths.png     # 20 sample GBM stock price paths
```

---

## How the hedge works

At **t=0**: sell one call option, collect the Black-Scholes premium. Buy Δ₀ shares to hedge — this is the initial replicating position.

At each **rebalancing date**: recompute delta given current stock price and remaining time. Buy or sell shares to match the new delta. Cash account accrues interest at rate r between rebalances.

At **expiry**: liquidate the stock position, pay the option buyer their payoff. Whatever cash remains is the hedging P&L.

In continuous time this P&L would be exactly zero on every path — the Black-Scholes replication is theoretically perfect. In discrete time, delta goes stale between rebalances: the stock moves but the hedge doesn't, creating a mismatch proportional to gamma times the squared stock move. The less frequently you rebalance, the larger those mismatches accumulate.

---

## Parameters

All configurable at the top of `analysis.py`:

```python
S0    = 100    # initial spot price
K     = 100    # strike (at-the-money)
r     = 0.05   # 5% risk-free rate
sigma = 0.20   # 20% annualised volatility
T     = 1.0    # 1 year to expiry
NUM_PATHS = 5000
NUM_STEPS = 252   # daily time grid
```

---

## Key theoretical result

Hedging error scales as:

```
std(P&L) ∝ σ / √N
```

where N is the number of rebalances per year. Doubling rebalancing frequency reduces hedging error by √2 ≈ 41% — strongly diminishing returns. Once transaction costs are included (bid-ask spread, market impact), there is an optimal rebalancing frequency that balances variance reduction against trading costs.

---

## What breaks this model

This simulation assumes the ideal case — constant volatility, no transaction costs, and hedging under the same model used to simulate the stock. In practice:

- **Volatility is stochastic** — the vol smile exists precisely because Black-Scholes assumes constant σ. Hedging with the wrong vol creates systematic P&L bias proportional to (σ²_realised − σ²_hedge).
- **Transaction costs** shift the optimal rebalancing frequency from "as often as possible" to roughly weekly for liquid equities with $0.01/share spreads.
- **Jump risk** — large discrete moves cannot be hedged continuously and create irreducible hedging error regardless of rebalancing frequency.

---

## Extensions (not yet implemented)

- **Transaction cost optimisation** — find the rebalancing frequency that minimises variance + cost jointly
- **Vol mismatch** — hedge with σ=0.20, simulate with σ=0.25, measure the systematic P&L bias
- **Heston model** — replace constant σ with a mean-reverting stochastic variance process; observe the vol smile that emerges
- **Gamma scalping attribution** — decompose path P&L into gamma gains vs theta decay at each step

---

## Dependencies

- Python 3.8+
- numpy, scipy, matplotlib

No finance libraries — everything is implemented from scratch.
