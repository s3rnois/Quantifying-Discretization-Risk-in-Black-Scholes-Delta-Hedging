"""
analysis.py
-----------
Run all experiments, generate all plots, and print summary statistics.

Run this file after the other three modules are in place:
    python analysis.py

Outputs:  plots/gbm_sample_paths.png
          plots/pnl_histograms.png
          plots/std_vs_frequency.png
          plots/example_delta_path.png
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mtick
import os

from simulate_paths   import simulate_gbm_paths, plot_sample_paths
from hedge_simulation import hedge_all_paths, hedge_one_path
from bs_pricer        import price as bs_price

# ── Parameters ────────────────────────────────────────────────────────────────

PARAMS = dict(
    S0    = 100,    # initial spot
    K     = 100,    # strike (ATM)
    r     = 0.05,   # 5% risk-free rate
    sigma = 0.20,   # 20% vol
    T     = 1.0,    # 1 year to expiry
)
NUM_STEPS = 252     # daily time steps (1 trading year)
NUM_PATHS = 5000    # Monte Carlo paths
SEED      = 42

os.makedirs("plots", exist_ok=True)


# ── Simulate paths ─────────────────────────────────────────────────────────────

print("Simulating stock price paths...")
paths, times = simulate_gbm_paths(
    S0=PARAMS["S0"], r=PARAMS["r"], sigma=PARAMS["sigma"],
    T=PARAMS["T"], num_steps=NUM_STEPS, num_paths=NUM_PATHS, seed=SEED
)

# Plot 0: Sample GBM paths
plot_sample_paths(paths, times, num_display=20,
                  save_path="plots/gbm_sample_paths.png")
plt.close("all")
print("  → plots/gbm_sample_paths.png")


# ── Rebalancing configurations ─────────────────────────────────────────────────

CONFIGS = [
    # (label,              rebalance_freq_in_steps, steps_per_year_equiv)
    ("Continuous (daily)",  1,    252),
    ("Every 2 days",        2,    126),
    ("Weekly",              5,     50),
    ("Bi-weekly",          10,     25),
    ("Monthly",            21,     12),
    ("Quarterly",          63,      4),
    ("Never (static)",    NUM_STEPS, 1),   # hedge once at t=0, never adjust
]

# ── Run simulations ────────────────────────────────────────────────────────────

print("\nRunning hedging simulations...")
results = {}
for label, freq, rebalances_per_year in CONFIGS:
    pnls = hedge_all_paths(
        paths, times,
        K=PARAMS["K"], r=PARAMS["r"], sigma=PARAMS["sigma"],
        rebalance_freq=freq
    )
    results[label] = dict(
        pnls=pnls,
        freq=freq,
        rebalances_per_year=rebalances_per_year,
        mean=pnls.mean(),
        std=pnls.std(),
        p5=np.percentile(pnls, 5),
        p95=np.percentile(pnls, 95),
    )
    print(f"  {label:30s}  rebal/yr={rebalances_per_year:4d}  "
          f"mean={pnls.mean():+.3f}  std={pnls.std():.3f}")


# ── Plot 1: P&L Histograms (3 key frequencies) ────────────────────────────────

HIST_KEYS = ["Continuous (daily)", "Weekly", "Never (static)"]
HIST_COLORS = ["#2ecc71", "#3498db", "#e74c3c"]

fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
fig.suptitle("Hedging P&L Distribution by Rebalancing Frequency\n"
             "(Each histogram = 5,000 simulated option lifecycles)",
             fontsize=13, fontweight="bold", y=1.02)

for ax, key, color in zip(axes, HIST_KEYS, HIST_COLORS):
    r = results[key]
    ax.hist(r["pnls"], bins=80, color=color, alpha=0.85, edgecolor="white", lw=0.3)
    ax.axvline(0, color="black", lw=1.5, linestyle="--", label="Zero P&L")
    ax.axvline(r["mean"], color="navy", lw=1.5, linestyle="-",
               label=f"Mean={r['mean']:+.3f}")

    ax.set_title(f"{key}\nStd Dev = {r['std']:.3f}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Final Hedging P&L ($)", fontsize=10)
    ax.set_ylabel("Count", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Shade 5th–95th percentile
    ax.axvspan(r["p5"], r["p95"], alpha=0.12, color=color, label="5th–95th pct")

plt.tight_layout()
fig.savefig("plots/pnl_histograms.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n  → plots/pnl_histograms.png")


# ── Plot 2: Std Dev vs Rebalancing Frequency ──────────────────────────────────

fig, ax = plt.subplots(figsize=(10, 5))

x_rebal = np.array([results[k]["rebalances_per_year"] for k in results])
y_std   = np.array([results[k]["std"] for k in results])
labels  = list(results.keys())

# Sort by frequency
idx = np.argsort(x_rebal)
x_rebal, y_std, labels = x_rebal[idx], y_std[idx], [labels[i] for i in idx]

ax.scatter(x_rebal, y_std, s=100, zorder=5, color="#3498db", edgecolors="navy", lw=1.5)
ax.plot(x_rebal, y_std, color="#3498db", lw=1.5, linestyle="--", alpha=0.6)

for xi, yi, lbl in zip(x_rebal, y_std, labels):
    ax.annotate(lbl, (xi, yi), textcoords="offset points", xytext=(8, 4),
                fontsize=8, color="dimgray")

# Theoretical fit: std ∝ 1/√(rebalances)   (Black-Scholes theory)
x_fit = np.linspace(1, 260, 300)
scale = y_std[0] * np.sqrt(x_rebal[0])          # calibrate to the "never" point
y_fit = scale / np.sqrt(x_fit)
ax.plot(x_fit, y_fit, color="coral", lw=2, linestyle="-",
        label=r"Theoretical: std $\propto 1/\sqrt{N}$", alpha=0.8)

ax.set_xlabel("Rebalances per Year", fontsize=12)
ax.set_ylabel("Std Dev of Hedging P&L ($)", fontsize=12)
ax.set_title("Hedging Error Shrinks With Rebalancing Frequency\n"
             "(more frequent hedging = tighter P&L distribution)", fontsize=12, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(-5, 265)

plt.tight_layout()
fig.savefig("plots/std_vs_frequency.png", dpi=150, bbox_inches="tight")
plt.close()
print("  → plots/std_vs_frequency.png")


# ── Plot 3: Example path with delta overlay ───────────────────────────────────

# Pick an interesting path: one that crosses the strike a few times
example_path_idx = 7   # fixed for reproducibility
ex_path = paths[example_path_idx]

_, ledger_daily  = hedge_one_path(ex_path, times, PARAMS["K"], PARAMS["r"],
                                   PARAMS["sigma"], rebalance_freq=1)
_, ledger_weekly = hedge_one_path(ex_path, times, PARAMS["K"], PARAMS["r"],
                                   PARAMS["sigma"], rebalance_freq=5)

fig = plt.figure(figsize=(12, 7))
gs  = gridspec.GridSpec(2, 1, height_ratios=[2, 1], hspace=0.05)

ax_top = fig.add_subplot(gs[0])
ax_bot = fig.add_subplot(gs[1], sharex=ax_top)

# Top: stock price + strike
ax_top.plot(ledger_daily["times"], ledger_daily["stock_price"],
            color="#2c3e50", lw=1.5, label="Stock price")
ax_top.axhline(PARAMS["K"], color="gray", lw=1, linestyle="--", label=f"Strike K={PARAMS['K']}")
ax_top.fill_between(ledger_daily["times"], PARAMS["K"], ledger_daily["stock_price"],
                    where=ledger_daily["stock_price"] > PARAMS["K"],
                    alpha=0.15, color="green", label="ITM (call)")
ax_top.fill_between(ledger_daily["times"], PARAMS["K"], ledger_daily["stock_price"],
                    where=ledger_daily["stock_price"] < PARAMS["K"],
                    alpha=0.15, color="red", label="OTM (call)")
ax_top.set_ylabel("Stock Price ($)", fontsize=11)
ax_top.set_title("Example Path: Stock Price & Delta Over Time\n"
                 "(how the hedge responds as the option moves in/out of the money)",
                 fontsize=12, fontweight="bold")
ax_top.legend(loc="upper left", fontsize=9)
ax_top.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
ax_top.grid(True, alpha=0.3)
plt.setp(ax_top.get_xticklabels(), visible=False)

# Bottom: delta (daily vs weekly)
ax_bot.plot(ledger_daily["times"], ledger_daily["delta"],
            color="#2ecc71", lw=1.5, label="Delta (daily hedge)")
ax_bot.step(ledger_weekly["times"], ledger_weekly["delta"],
            color="#e74c3c", lw=1.5, where="post", label="Delta (weekly hedge)", alpha=0.8)
ax_bot.axhline(0.5, color="navy", lw=0.8, linestyle=":", label="Δ=0.5 (ATM)")
ax_bot.set_ylabel("Delta (shares held)", fontsize=11)
ax_bot.set_xlabel("Time (years)", fontsize=11)
ax_bot.set_ylim(-0.05, 1.05)
ax_bot.legend(loc="upper left", fontsize=9)
ax_bot.grid(True, alpha=0.3)
ax_bot.set_yticks([0, 0.25, 0.5, 0.75, 1.0])

plt.tight_layout()
fig.savefig("plots/example_delta_path.png", dpi=150, bbox_inches="tight")
plt.close()
print("  → plots/example_delta_path.png")


# ── Summary statistics ─────────────────────────────────────────────────────────

print("\n" + "=" * 65)
print(f"{'SUMMARY':^65}")
print("=" * 65)
print(f"Option: {PARAMS['T']:.0f}yr ATM call, S0={PARAMS['S0']}, K={PARAMS['K']}, "
      f"σ={PARAMS['sigma']:.0%}, r={PARAMS['r']:.0%}")
C0 = bs_price(PARAMS["S0"], PARAMS["K"], PARAMS["T"], PARAMS["r"], PARAMS["sigma"])
print(f"Initial call premium (Black-Scholes): ${C0:.4f}")
print(f"Paths simulated: {NUM_PATHS:,}  |  Time steps: {NUM_STEPS}\n")

print(f"{'Strategy':<28} {'Rebal/yr':>10} {'Mean P&L':>12} {'Std Dev':>10} {'5th pct':>10} {'95th pct':>10}")
print("-" * 82)
for k, v in sorted(results.items(), key=lambda x: -x[1]["rebalances_per_year"]):
    print(f"{k:<28} {v['rebalances_per_year']:>10d} {v['mean']:>+12.4f} {v['std']:>10.4f} "
          f"{v['p5']:>10.4f} {v['p95']:>10.4f}")

print("\nKey takeaway: Mean P&L ≈ 0 across all strategies (replication argument).")
print("              Std Dev decreases as rebalancing becomes more frequent.")
print("              Theory predicts: std ∝ σ * √(Δt) = σ / √(rebalances/yr)")
print("\nAll plots saved to /plots/ directory.")
