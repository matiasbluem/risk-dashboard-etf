"""
utils/monte_carlo.py
====================
Monte Carlo simulation of future portfolio returns via bootstrapping.

Methodology — Bootstrapped Historical Returns
----------------------------------------------
Rather than fitting a parametric distribution (e.g., log-normal), we resample
with replacement from the actual observed daily return series. This approach:

  1. Preserves the empirical return distribution (skewness, fat tails).
  2. Avoids normality assumptions that understate tail risk.
  3. Is widely used by risk managers alongside parametric VaR for cross-validation.

Each simulation path = product of T randomly drawn daily returns applied to
the initial portfolio value.
"""

import numpy as np
import pandas as pd


def run_monte_carlo(
    port_returns: pd.Series,
    n_simulations: int = 1000,
    horizon: int = 252,
    initial_capital: float = 100_000.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run a bootstrapped Monte Carlo simulation.

    Parameters
    ----------
    port_returns    : Historical daily portfolio returns (used as the draw pool).
    n_simulations   : Number of independent simulation paths.
    horizon         : Forward-looking horizon in trading days.
    initial_capital : Starting portfolio NAV in dollars.
    seed            : Random seed for reproducibility.

    Returns
    -------
    paths   : ndarray of shape (horizon, n_simulations) — portfolio value paths.
    var_dist: ndarray of shape (n_simulations,) — total return at horizon end
              expressed as a fraction (e.g., −0.12 = −12% loss).
    """
    rng = np.random.default_rng(seed)

    clean_returns = port_returns.dropna().values

    # Bootstrap: draw (horizon × n_simulations) returns with replacement
    draws = rng.choice(clean_returns, size=(horizon, n_simulations), replace=True)

    # Cumulative product of (1 + r) along the time axis
    cum_factors = np.cumprod(1 + draws, axis=0)          # shape: (horizon, n_sims)
    paths       = initial_capital * cum_factors            # dollar values

    # Terminal return distribution (fraction of initial capital)
    terminal_values = paths[-1, :]
    var_dist        = (terminal_values - initial_capital) / initial_capital

    return paths, var_dist


def compute_mc_var(var_dist: np.ndarray, confidence: float = 0.95) -> float:
    """
    Extract VaR from the simulated terminal return distribution.

    Parameters
    ----------
    var_dist   : Array of terminal fractional returns from run_monte_carlo.
    confidence : Confidence level (e.g., 0.95).

    Returns
    -------
    Positive float representing the loss threshold.
    """
    loss_quantile = 1.0 - confidence
    return float(-np.percentile(var_dist, loss_quantile * 100))


def compute_mc_cvar(var_dist: np.ndarray, confidence: float = 0.95) -> float:
    """
    Conditional VaR (Expected Shortfall) from the simulated distribution.

    CVaR = average loss in the worst (1 − confidence) fraction of scenarios.

    Returns
    -------
    Positive float.
    """
    threshold = -compute_mc_var(var_dist, confidence)   # negative return
    tail      = var_dist[var_dist <= threshold]
    if len(tail) == 0:
        return compute_mc_var(var_dist, confidence)
    return float(-tail.mean())
