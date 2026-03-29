"""
utils/risk_metrics.py
=====================
Pure numerical functions for portfolio risk analysis.
All functions accept/return pandas Series or DataFrames and plain numpy arrays.
No Streamlit imports — this module is framework-agnostic.

Key Methodologies
-----------------
Historical VaR  : Non-parametric; uses the empirical loss distribution.
Parametric VaR  : Variance-covariance; assumes normally distributed returns.
Rolling Vol     : Annualised standard deviation over a rolling window (×√252).
Max Drawdown    : Peak-to-trough percentage decline over the full history.
Sharpe Ratio    : (Mean annual return − 0) / Annual volatility (Rf = 0 for simplicity).
"""

import numpy as np
import pandas as pd
from scipy import stats


# ── Returns ───────────────────────────────────────────────────────────────────

def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute simple percentage daily returns for each asset.

    Parameters
    ----------
    prices : DataFrame of adjusted close prices.

    Returns
    -------
    DataFrame of daily returns (first row is NaN, dropped).
    """
    return prices.pct_change().dropna()


def compute_portfolio_returns(
    returns: pd.DataFrame,
    weights: np.ndarray,
) -> pd.Series:
    """
    Weighted sum of asset returns → portfolio daily returns.

    Parameters
    ----------
    returns : DataFrame of daily asset returns (T × N).
    weights : 1-D array of portfolio weights summing to 1.0.

    Returns
    -------
    Series of daily portfolio returns.
    """
    # Ensure weights align with DataFrame columns
    return (returns * weights).sum(axis=1)


# ── Portfolio value & drawdown ─────────────────────────────────────────────────

def compute_portfolio_value(
    port_returns: pd.Series,
    initial_capital: float = 100_000.0,
) -> pd.Series:
    """
    Convert daily returns to a cumulative portfolio value series.

    Parameters
    ----------
    port_returns    : Daily portfolio returns.
    initial_capital : Starting NAV in dollars.

    Returns
    -------
    Series of portfolio value over time (includes initial value at t=0).
    """
    cumulative = (1 + port_returns).cumprod()
    # Prepend t=0 so the chart starts at initial_capital
    t0 = pd.Series(
        [1.0],
        index=[port_returns.index[0] - pd.Timedelta(days=1)],
    )
    cumulative = pd.concat([t0, cumulative])
    return cumulative * initial_capital


def compute_drawdown_series(port_values: pd.Series) -> pd.Series:
    """
    Drawdown at each point in time as a fraction of the running peak.

    Returns
    -------
    Series of non-positive drawdown values (0 = at peak).
    """
    peak = port_values.cummax()
    return (port_values - peak) / peak


def compute_max_drawdown(port_values: pd.Series) -> float:
    """
    Maximum peak-to-trough percentage decline.

    Returns
    -------
    Float ≤ 0 representing the worst drawdown (e.g. -0.35 = −35%).
    """
    dd = compute_drawdown_series(port_values)
    return float(dd.min())


# ── Value at Risk ─────────────────────────────────────────────────────────────

def compute_historical_var(
    port_returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """
    Historical (non-parametric) Value at Risk.

    Sorts the empirical return distribution and reads off the loss at the
    (1 − confidence) quantile.

    Parameters
    ----------
    port_returns : Daily portfolio returns.
    confidence   : Confidence level (e.g. 0.95 for 95% VaR).

    Returns
    -------
    Positive float representing the daily loss threshold.
    Example: 0.023 means "we expect to lose ≤ 2.3% on 95% of days."
    """
    loss_quantile = 1.0 - confidence
    var = -np.percentile(port_returns.dropna(), loss_quantile * 100)
    return float(var)


def compute_parametric_var(
    port_returns: pd.Series,
    confidence: float = 0.95,
) -> float:
    """
    Parametric (variance-covariance) Value at Risk.

    Assumes portfolio returns are normally distributed.
    VaR = μ + z × σ   where z is the confidence-level z-score.

    Parameters
    ----------
    port_returns : Daily portfolio returns.
    confidence   : Confidence level (e.g. 0.95 for 95% VaR).

    Returns
    -------
    Positive float representing the estimated daily loss threshold.
    """
    mu    = port_returns.mean()
    sigma = port_returns.std()
    z     = stats.norm.ppf(1.0 - confidence)   # negative for loss tail
    var   = -(mu + z * sigma)
    return float(var)


def compute_component_var(
    returns: pd.DataFrame,
    weights: np.ndarray,
    confidence: float = 0.95,
) -> pd.Series:
    """
    Component VaR — each asset's marginal contribution to total portfolio VaR.

    Uses the parametric (covariance) method.
    Sum of component VaRs equals the total parametric VaR.

    Returns
    -------
    Series indexed by asset ticker.
    """
    cov       = returns.cov().values
    port_var  = weights @ cov @ weights          # portfolio variance
    port_std  = np.sqrt(port_var)
    z         = stats.norm.ppf(1.0 - confidence)
    # Marginal contribution = ∂σ_p/∂w_i  ×  z
    marginal  = (cov @ weights) / port_std * (-z)
    component = weights * marginal
    return pd.Series(component, index=returns.columns)


# ── Volatility ────────────────────────────────────────────────────────────────

def compute_rolling_volatility(
    port_returns: pd.Series,
    window: int = 30,
) -> pd.Series:
    """
    Annualised rolling standard deviation of portfolio returns.

    Parameters
    ----------
    port_returns : Daily portfolio returns.
    window       : Look-back period in trading days.

    Returns
    -------
    Series of annualised rolling volatility.
    """
    return port_returns.rolling(window=window).std() * np.sqrt(252)


# ── Correlation ───────────────────────────────────────────────────────────────

def compute_correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Pairwise Pearson correlation matrix of asset returns.

    Returns
    -------
    DataFrame with assets as both rows and columns.
    """
    return returns.corr()


# ── Additional statistics ─────────────────────────────────────────────────────

def compute_skew_kurtosis(port_returns: pd.Series) -> tuple[float, float]:
    """Return (skewness, excess kurtosis) of daily returns."""
    return float(port_returns.skew()), float(port_returns.kurtosis())


def compute_calmar_ratio(ann_return: float, max_dd: float) -> float:
    """Calmar ratio = annualised return / |max drawdown|."""
    if max_dd == 0:
        return np.nan
    return ann_return / abs(max_dd)


def compute_sortino_ratio(port_returns: pd.Series, rf_daily: float = 0.0) -> float:
    """
    Sortino ratio using downside deviation (negative returns only).

    Parameters
    ----------
    port_returns : Daily portfolio returns.
    rf_daily     : Daily risk-free rate (default 0).
    """
    excess      = port_returns - rf_daily
    downside    = excess[excess < 0]
    down_std    = downside.std() * np.sqrt(252)
    ann_excess  = excess.mean() * 252
    if down_std == 0:
        return np.nan
    return ann_excess / down_std
