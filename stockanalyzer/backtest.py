"""Vectorized backtest engine.

Core correctness rule: a position decided on bar t is only *applied* to the return
of bar t+1. This is enforced by shifting the target-position series by one bar, which
removes look-ahead bias. Transaction costs (commission + slippage, in basis points)
are charged whenever the position changes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import metrics as m
from .strategy import Strategy

__all__ = ["BacktestResult", "run"]


@dataclass
class BacktestResult:
    equity: pd.Series
    returns: pd.Series
    position: pd.Series
    trades: pd.DataFrame
    stats: dict[str, float] = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        bits = ", ".join(f"{k}={v:.4f}" for k, v in self.stats.items())
        return f"BacktestResult({bits})"


def _extract_trades(position: pd.Series, price: pd.Series) -> pd.DataFrame:
    """Build a trade log from a (shifted) position series.

    A trade opens when position goes from 0 to non-zero and closes when it returns
    to 0 or flips sign. PnL is the position-weighted price return over the holding.
    """
    rows: list[dict] = []
    entry_idx = None
    entry_price = np.nan
    side = 0.0
    pos = position.fillna(0.0)

    for ts, p in pos.items():
        if side == 0.0 and p != 0.0:
            entry_idx, entry_price, side = ts, price.loc[ts], p
        elif side != 0.0 and (p == 0.0 or np.sign(p) != np.sign(side)):
            exit_price = price.loc[ts]
            pnl = side * (exit_price / entry_price - 1.0)
            rows.append(
                {
                    "entry": entry_idx,
                    "exit": ts,
                    "side": side,
                    "entry_price": entry_price,
                    "exit_price": exit_price,
                    "pnl": pnl,
                }
            )
            if p != 0.0:  # flipped straight into a new trade
                entry_idx, entry_price, side = ts, exit_price, p
            else:
                side = 0.0

    if side != 0.0 and entry_idx is not None:  # close open trade at the last bar
        ts = pos.index[-1]
        exit_price = price.loc[ts]
        rows.append(
            {
                "entry": entry_idx,
                "exit": ts,
                "side": side,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "pnl": side * (exit_price / entry_price - 1.0),
            }
        )
    return pd.DataFrame(rows)


def run(
    df: pd.DataFrame,
    strategy: Strategy,
    *,
    cost_bps: float = 0.0,
    slippage_bps: float = 0.0,
    periods_per_year: int = m.PERIODS_DAILY,
    price_col: str = "close",
) -> BacktestResult:
    """Backtest `strategy` over `df` and return equity, returns, trades and stats.

    cost_bps / slippage_bps are charged on the absolute change in position
    (e.g. entering then exiting a full long pays the cost twice).
    """
    price = df[price_col].astype("float64")
    bar_returns = price.pct_change().fillna(0.0)

    target = strategy.positions(df).reindex(df.index).fillna(0.0).astype("float64")
    # Shift by one bar: decide on t, act on t+1. This is the anti-look-ahead guard.
    applied = target.shift(1).fillna(0.0)

    gross = applied * bar_returns

    turnover = applied.diff().abs().fillna(applied.abs())
    cost_rate = (cost_bps + slippage_bps) / 10_000.0
    costs = turnover * cost_rate

    net = gross - costs
    equity = (1.0 + net).cumprod()

    trades = _extract_trades(applied, price)
    stats = m.summary(net, periods_per_year=periods_per_year, trades=trades)

    return BacktestResult(
        equity=equity.rename("equity"),
        returns=net.rename("returns"),
        position=applied.rename("position"),
        trades=trades,
        stats=stats,
    )
