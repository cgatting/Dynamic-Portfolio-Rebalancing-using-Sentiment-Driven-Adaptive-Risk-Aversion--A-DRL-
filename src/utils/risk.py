"""
Risk utility functions for CVaR and related metrics.
"""

import numpy as np
from typing import Sequence


def compute_cvar(losses: Sequence[float], alpha: float = 0.95) -> float:
    """
    Compute Conditional Value-at-Risk (CVaR) at confidence level alpha.

    Args:
        losses: Sequence of loss values (positive means loss). Typically -returns.
        alpha: Confidence level in (0,1), e.g., 0.95

    Returns:
        CVaR scalar value (mean of the worst alpha-tail)
    """
    if losses is None:
        return 0.0
    arr = np.asarray(losses, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    # Empirical VaR at alpha
    var_alpha = np.quantile(arr, alpha)
    tail = arr[arr >= var_alpha]
    if tail.size == 0:
        return float(var_alpha)
    return float(np.mean(tail))


def max_drawdown(values: Sequence[float]) -> float:
    """Compute maximum drawdown from a sequence of portfolio values."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return 0.0
    peak = -np.inf
    mdd = 0.0
    for v in arr:
        peak = max(peak, v)
        if peak > 0:
            dd = (peak - v) / peak
            mdd = max(mdd, dd)
    return float(mdd)


def sharpe_ratio(returns: Sequence[float], risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
    """Compute annualized Sharpe ratio from periodic returns."""
    arr = np.asarray(returns, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    excess = arr - (risk_free_rate / periods_per_year)
    mu = np.mean(excess)
    sigma = np.std(excess) + 1e-12
    return float(mu / sigma * np.sqrt(periods_per_year))