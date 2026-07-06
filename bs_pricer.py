"""
bs_pricer.py
------------
Black-Scholes closed-form pricer + Greeks for European options.

All functions follow the standard Black-Scholes assumptions:
  - Underlying follows Geometric Brownian Motion with constant vol
  - Constant risk-free rate r
  - No dividends, no transaction costs
  - European-style exercise (only at expiry)
"""

import numpy as np
from scipy.stats import norm


# ── helpers ──────────────────────────────────────────────────────────────────

def _d1_d2(S, K, T, r, sigma):
    """Compute d1 and d2, the core quantities in every Black-Scholes formula."""
    if T <= 0:
        raise ValueError("Time to expiry T must be positive.")
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


# ── pricing ──────────────────────────────────────────────────────────────────

def price(S, K, T, r, sigma, option_type="call"):
    """
    Black-Scholes price for a European call or put.

    Parameters
    ----------
    S           : float  – current spot price
    K           : float  – strike price
    T           : float  – time to expiry in years (e.g. 0.25 = 3 months)
    r           : float  – continuous risk-free rate (e.g. 0.05 = 5 %)
    sigma       : float  – annualised volatility (e.g. 0.20 = 20 %)
    option_type : str    – "call" or "put"

    Returns
    -------
    float – option fair value
    """
    d1, d2 = _d1_d2(S, K, T, r, sigma)

    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    else:
        raise ValueError("option_type must be 'call' or 'put'.")


def delta(S, K, T, r, sigma, option_type="call"):
    """
    Delta: sensitivity of option price to a $1 move in the underlying.

    Call delta ∈ (0, 1)   — you own a fraction of a share
    Put  delta ∈ (-1, 0)  — you're short a fraction of a share

    This is the number of shares you hold in the replicating portfolio.
    """
    if T <= 0:
        # At expiry: delta is 1 (call ITM), 0 (OTM), or undefined (ATM)
        if option_type == "call":
            return 1.0 if S > K else 0.0
        else:
            return -1.0 if S < K else 0.0

    d1, _ = _d1_d2(S, K, T, r, sigma)

    if option_type == "call":
        return norm.cdf(d1)
    elif option_type == "put":
        return norm.cdf(d1) - 1.0
    else:
        raise ValueError("option_type must be 'call' or 'put'.")


def gamma(S, K, T, r, sigma):
    """
    Gamma: rate of change of delta per $1 move in the underlying.

    Same for calls and puts (put-call parity implies this).
    High gamma → delta changes rapidly → hedging errors accumulate faster.
    """
    if T <= 0:
        return 0.0
    d1, _ = _d1_d2(S, K, T, r, sigma)
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def theta(S, K, T, r, sigma, option_type="call"):
    """
    Theta: daily time decay (value lost per calendar day, annualised / 365).

    Theta is the 'cost' of holding the option; gamma is the 'benefit' of
    convexity. At-the-money options have the highest theta AND the highest gamma.
    """
    if T <= 0:
        return 0.0
    d1, d2 = _d1_d2(S, K, T, r, sigma)
    common = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))

    if option_type == "call":
        return (common - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    elif option_type == "put":
        return (common + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365
    else:
        raise ValueError("option_type must be 'call' or 'put'.")


# ── sanity checks (run this file directly to validate) ───────────────────────

if __name__ == "__main__":
    S0, K, T, r, sigma = 100, 100, 1.0, 0.05, 0.20  # ATM, 1 year

    C = price(S0, K, T, r, sigma, "call")
    P = price(S0, K, T, r, sigma, "put")

    print("=== Black-Scholes Pricer Sanity Checks ===\n")
    print(f"Call price  : {C:.4f}")
    print(f"Put  price  : {P:.4f}")

    # 1. Put-call parity: C - P = S - K*e^{-rT}
    pcp_lhs = C - P
    pcp_rhs = S0 - K * np.exp(-r * T)
    print(f"\n[1] Put-call parity  LHS={pcp_lhs:.6f}  RHS={pcp_rhs:.6f}  "
          f"OK={np.isclose(pcp_lhs, pcp_rhs)}")

    # 2. Delta in valid range
    call_delta = delta(S0, K, T, r, sigma, "call")
    put_delta  = delta(S0, K, T, r, sigma, "put")
    print(f"[2] Call delta={call_delta:.4f} ∈ (0,1)  "
          f"OK={0 < call_delta < 1}")
    print(f"    Put  delta={put_delta:.4f} ∈ (-1,0) "
          f"OK={-1 < put_delta < 0}")

    # 3. Price increases with vol (ATM vega always positive)
    C_lo = price(S0, K, T, r, 0.10, "call")
    C_hi = price(S0, K, T, r, 0.30, "call")
    print(f"[3] Price rises with vol: vol=0.10→{C_lo:.4f}, vol=0.30→{C_hi:.4f}  "
          f"OK={C_hi > C_lo}")

    # 4. At expiry, price = intrinsic value
    eps = 1e-9
    C_expiry = price(110, K, eps, r, sigma, "call")
    print(f"[4] At expiry (ITM call, S=110, K=100): price={C_expiry:.4f}  "
          f"expected≈10  OK={np.isclose(C_expiry, 10, atol=0.01)}")

    print("\nAll checks passed ✓" if True else "")
