"""Performance metrics computed from a strategy's return/equity series.

Annualization factor depends on the bar interval: ~252 trading days for stocks,
365 for 24/7 crypto. Pass `periods_per_year` accordingly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "total_return",
    "cagr",
    "volatility",
    "sharpe",
    "sortino",
    "max_drawdown",
    "summary",
    "PERIODS_DAILY",
    "PERIODS_CRYPTO",
]

PERIODS_DAILY = 252
PERIODS_CRYPTO = 365


def _equity_from_returns(returns: pd.Series) -> pd.Series:
    return (1.0 + returns.fillna(0.0)).cumprod()


def total_return(returns: pd.Series) -> float:
    """Total compounded return over the whole period (0.25 == +25%)."""
    if returns.empty:
        return 0.0
    return float(_equity_from_returns(returns).iloc[-1] - 1.0)


def cagr(returns: pd.Series, periods_per_year: int = PERIODS_DAILY) -> float:
    """Compound annual growth rate."""
    n = returns.count()
    if n == 0:
        return 0.0
    growth = _equity_from_returns(returns).iloc[-1]
    if growth <= 0:
        return -1.0
    years = n / periods_per_year
    if years <= 0:
        return 0.0
    return float(growth ** (1.0 / years) - 1.0)


def volatility(returns: pd.Series, periods_per_year: int = PERIODS_DAILY) -> float:
    """Annualized standard deviation of returns."""
    return float(returns.std(ddof=0) * np.sqrt(periods_per_year))


def sharpe(returns: pd.Series, periods_per_year: int = PERIODS_DAILY, rf: float = 0.0) -> float:
    """Annualized Sharpe ratio (rf is the per-period risk-free rate)."""
    excess = returns - rf
    sd = excess.std(ddof=0)
    if sd == 0 or np.isnan(sd):
        return 0.0
    return float(excess.mean() / sd * np.sqrt(periods_per_year))


def sortino(returns: pd.Series, periods_per_year: int = PERIODS_DAILY, rf: float = 0.0) -> float:
    """Annualized Sortino ratio (downside-deviation denominator)."""
    excess = returns - rf
    downside = excess.clip(upper=0.0)
    dd = np.sqrt((downside**2).mean())
    if dd == 0 or np.isnan(dd):
        return 0.0
    return float(excess.mean() / dd * np.sqrt(periods_per_year))


def max_drawdown(returns: pd.Series) -> float:
    """Worst peak-to-trough decline of the equity curve (negative number)."""
    if returns.empty:
        return 0.0
    equity = _equity_from_returns(returns)
    peak = equity.cummax()
    dd = equity / peak - 1.0
    return float(dd.min())


def summary(
    returns: pd.Series,
    *,
    periods_per_year: int = PERIODS_DAILY,
    trades: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Bundle the headline metrics into a dict."""
    out = {
        "total_return": total_return(returns),
        "cagr": cagr(returns, periods_per_year),
        "volatility": volatility(returns, periods_per_year),
        "sharpe": sharpe(returns, periods_per_year),
        "sortino": sortino(returns, periods_per_year),
        "max_drawdown": max_drawdown(returns),
    }
    if trades is not None and not trades.empty and "pnl" in trades:
        wins = trades["pnl"] > 0
        gross_win = trades.loc[wins, "pnl"].sum()
        gross_loss = -trades.loc[~wins, "pnl"].sum()
        out["num_trades"] = float(len(trades))
        out["win_rate"] = float(wins.mean())
        out["profit_factor"] = float(gross_win / gross_loss) if gross_loss > 0 else float("inf")
    return out
