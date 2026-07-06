"""
simulate_paths.py
-----------------
Simulate stock price paths under Geometric Brownian Motion (GBM) —
the same model Black-Scholes assumes when pricing options.

Key insight: if you price with Black-Scholes vol σ and simulate the stock
using the same σ, the expected hedging error is zero ON AVERAGE. Any
remaining error (variance) comes purely from discrete rebalancing.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick


def simulate_gbm_paths(S0, r, sigma, T, num_steps, num_paths, seed=42):
    """
    Simulate `num_paths` stock price paths over [0, T] with `num_steps` steps.

    Uses the exact GBM discretization (no Euler approximation):
        S(t+dt) = S(t) * exp[(r - σ²/2)dt + σ√dt * Z]
    where Z ~ N(0,1).

    Parameters
    ----------
    S0         : float – initial spot price
    r          : float – continuous risk-free rate
    sigma      : float – annualised volatility
    T          : float – total time horizon in years
    num_steps  : int   – number of time steps
    num_paths  : int   – number of independent simulated paths
    seed       : int   – random seed for reproducibility

    Returns
    -------
    paths : np.ndarray of shape (num_paths, num_steps + 1)
            paths[i, t] = stock price on path i at time step t
    times : np.ndarray of shape (num_steps + 1,)
            actual time values [0, dt, 2dt, ..., T]
    """
    rng = np.random.default_rng(seed)
    dt = T / num_steps

    # Draw all random shocks at once: shape (num_paths, num_steps)
    Z = rng.standard_normal((num_paths, num_steps))

    # GBM increment: log-return over each dt
    drift     = (r - 0.5 * sigma ** 2) * dt
    diffusion = sigma * np.sqrt(dt) * Z                # shape (num_paths, num_steps)

    # Cumulative log-return from t=0
    log_returns = np.cumsum(drift + diffusion, axis=1)  # shape (num_paths, num_steps)

    # Prepend t=0 (zero log-return)
    log_returns = np.hstack([np.zeros((num_paths, 1)), log_returns])

    paths = S0 * np.exp(log_returns)                    # shape (num_paths, num_steps+1)
    times = np.linspace(0, T, num_steps + 1)

    return paths, times


def plot_sample_paths(paths, times, num_display=15, title="Simulated GBM Stock Price Paths",
                      save_path=None):
    """
    Plot a handful of paths so you can visually confirm they look like stock prices:
    random walk with upward drift, never goes negative, variance fans out over time.
    """
    fig, ax = plt.subplots(figsize=(11, 5))

    cmap = plt.cm.viridis
    colors = [cmap(i / num_display) for i in range(num_display)]

    for i in range(min(num_display, len(paths))):
        ax.plot(times, paths[i], lw=0.9, alpha=0.75, color=colors[i])

    ax.set_xlabel("Time (years)", fontsize=12)
    ax.set_ylabel("Stock Price ($)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))

    # Annotate the spread at expiry
    final_prices = paths[:, -1]
    ax.axvline(times[-1], color="gray", lw=0.8, linestyle="--", alpha=0.5)
    ax.text(times[-1] * 0.98, final_prices.max() * 0.97,
            f"T={times[-1]:.1f}yr\nMin=${final_prices.min():.0f}\n"
            f"Max=${final_prices.max():.0f}\nMean=${final_prices.mean():.0f}",
            ha="right", fontsize=8, color="dimgray",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.7))

    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")

    return fig


# ── quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    params = dict(S0=100, r=0.05, sigma=0.20, T=1.0, num_steps=252, num_paths=1000)

    paths, times = simulate_gbm_paths(**params)

    print("=== Path Simulation Sanity Checks ===\n")
    print(f"Shape: {paths.shape}  (paths × time-steps+1)")
    print(f"All prices positive: {np.all(paths > 0)}")

    # Log-return should have mean ≈ (r - σ²/2)·T and std ≈ σ√T
    log_ret = np.log(paths[:, -1] / paths[:, 0])
    expected_mean = (params["r"] - 0.5 * params["sigma"] ** 2) * params["T"]
    expected_std  = params["sigma"] * np.sqrt(params["T"])

    print(f"\nLog-return of final price:")
    print(f"  Simulated mean : {log_ret.mean():.5f}   Expected: {expected_mean:.5f}")
    print(f"  Simulated std  : {log_ret.std():.5f}    Expected: {expected_std:.5f}")

    plot_sample_paths(paths, times, save_path="plots/gbm_sample_paths.png")
    plt.show()
