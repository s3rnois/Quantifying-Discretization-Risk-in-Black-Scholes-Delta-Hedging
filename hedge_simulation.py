"""
hedge_simulation.py
-------------------
Delta-hedging engine: simulates what happens when you sell a European call
option and manage the risk by continuously (well, discretely) trading shares.

The fundamental insight of Black-Scholes:
  If you delta-hedge CONTINUOUSLY, the hedge is PERFECT — your final P&L is
  exactly zero regardless of the stock path. In practice, you can only hedge
  at discrete intervals, which leaves a hedging error whose variance shrinks
  as rebalancing frequency increases.
"""

import numpy as np
from bs_pricer import price as bs_price, delta as bs_delta


def hedge_one_path(path, times, K, r, sigma, rebalance_freq,
                   option_type="call"):
    """
    Simulate delta-hedging a short option position along ONE stock price path.

    Strategy (seller's perspective):
      t=0  : Sell one option, collect premium C0.
             Buy Δ0 shares as a hedge (cost = Δ0 * S0, funded by cash account).
      t=i  : Recompute Δ_new given current S and remaining time.
             Buy/sell (Δ_new - Δ_old) shares; cash account adjusts.
             Cash account grows at risk-free rate r between steps.
      t=T  : Settle: pay option payoff, liquidate stock position.
             Remaining cash = hedging P&L.

    Parameters
    ----------
    path           : np.ndarray shape (num_steps+1,) – stock prices over time
    times          : np.ndarray shape (num_steps+1,) – corresponding time values
    K              : float – strike price
    r              : float – risk-free rate
    sigma          : float – volatility (used in BS model for delta calc)
    rebalance_freq : int   – rebalance every N steps (1=every step, 5=every 5th)
    option_type    : str   – "call" or "put"

    Returns
    -------
    float – final hedging P&L (positive = profit, negative = loss)
            Theoretically this should average to zero; variance is the signal.

    dict  – detailed ledger (useful for plotting one example path)
    """
    num_steps = len(path) - 1
    dt        = times[1] - times[0]
    T_total   = times[-1]

    S0 = path[0]
    T0 = T_total  # remaining time at t=0

    # Step 1: Sell the option, collect premium
    C0 = bs_price(S0, K, T0, r, sigma, option_type)
    cash = C0  # we receive the premium into our cash account

    # Step 2: Buy the initial delta hedge
    current_delta = bs_delta(S0, K, T0, r, sigma, option_type)
    stock_position = current_delta          # shares held
    cash -= current_delta * S0             # pay for the shares

    # Ledger for diagnostics
    ledger = {
        "times": [times[0]],
        "stock_price": [S0],
        "delta": [current_delta],
        "cash": [cash],
        "stock_value": [stock_position * S0],
        "portfolio_value": [cash + stock_position * S0],
    }

    # Step 3: Rebalance at each designated time step
    for step in range(1, num_steps + 1):
        t   = times[step]
        S   = path[step]
        T_remaining = T_total - t

        # Accrue interest on cash between last rebalance and now
        # (interest accrues continuously at rate r)
        dt_since_prev = t - times[step - 1]
        cash *= np.exp(r * dt_since_prev)

        # Rebalance only at designated frequency (or at final step always)
        is_rebalance_step = (step % rebalance_freq == 0) or (step == num_steps)

        if is_rebalance_step:
            new_delta = bs_delta(S, K, max(T_remaining, 0), r, sigma, option_type)
            delta_change = new_delta - current_delta

            # Buy/sell shares to match new delta
            cash -= delta_change * S
            stock_position = new_delta
            current_delta  = new_delta

        # Record state
        ledger["times"].append(t)
        ledger["stock_price"].append(S)
        ledger["delta"].append(current_delta)
        ledger["cash"].append(cash)
        ledger["stock_value"].append(stock_position * S)
        ledger["portfolio_value"].append(cash + stock_position * S)

    # Step 4: At expiry — unwind position and settle option
    S_T = path[-1]

    if option_type == "call":
        option_payoff = max(S_T - K, 0)
    else:
        option_payoff = max(K - S_T, 0)

    # Liquidate stock position
    cash += stock_position * S_T

    # Pay the option buyer their payoff
    cash -= option_payoff

    # cash is now the final P&L of the hedged position
    final_pnl = cash

    # Convert ledger lists to arrays
    for key in ledger:
        ledger[key] = np.array(ledger[key])

    return final_pnl, ledger


def hedge_all_paths(paths, times, K, r, sigma, rebalance_freq, option_type="call"):
    """
    Run the hedging simulation across ALL simulated paths and collect P&L.

    Parameters
    ----------
    paths          : np.ndarray (num_paths, num_steps+1)
    times          : np.ndarray (num_steps+1,)
    K, r, sigma    : floats – option parameters
    rebalance_freq : int    – rebalance every N steps
    option_type    : str

    Returns
    -------
    pnls : np.ndarray (num_paths,) – final hedging P&L for each path
    """
    num_paths = paths.shape[0]
    pnls = np.zeros(num_paths)

    for i in range(num_paths):
        pnl, _ = hedge_one_path(paths[i], times, K, r, sigma,
                                rebalance_freq, option_type)
        pnls[i] = pnl

    return pnls


# ── quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from simulate_paths import simulate_gbm_paths

    params = dict(S0=100, K=100, r=0.05, sigma=0.20, T=1.0)
    num_steps = 252  # daily steps
    num_paths = 2000

    paths, times = simulate_gbm_paths(
        S0=params["S0"], r=params["r"], sigma=params["sigma"],
        T=params["T"], num_steps=num_steps, num_paths=num_paths
    )

    print("=== Hedging Engine Test ===\n")

    for freq_label, freq in [("Daily (every step)", 1), ("Weekly (~every 5)", 5), ("Never (t=0 only)", num_steps)]:
        pnls = hedge_all_paths(paths, times, K=params["K"],
                               r=params["r"], sigma=params["sigma"],
                               rebalance_freq=freq)
        print(f"{freq_label:30s}  Mean P&L={pnls.mean():+.4f}  Std={pnls.std():.4f}")

    print("\nAs expected: mean P&L ≈ 0 in all cases; std decreases with frequency.")
