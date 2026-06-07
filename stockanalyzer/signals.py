"""Turn indicators into discrete trading signals.

A *signal* is a Series of {+1, 0, -1} (long / flat / short intent) aligned to the
price index. Signals are deliberately kept separate from strategies so they can be
reused and composed. They describe intent on the *current* bar; the backtest engine
is responsible for shifting them to avoid look-ahead bias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind

__all__ = [
    "rsi_reversion",
    "macd_cross",
    "bollinger_breakout",
    "to_position",
]


def rsi_reversion(close: pd.Series, period: int = 14, low: float = 30.0, high: float = 70.0) -> pd.Series:
    """Mean-reversion: buy oversold (RSI < low), sell overbought (RSI > high)."""
    r = ind.rsi(close, period)
    sig = pd.Series(0, index=close.index, dtype="int64")
    sig[r < low] = 1
    sig[r > high] = -1
    return sig.rename("signal")


def macd_cross(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.Series:
    """Trend following: +1 when MACD line is above its signal line, else -1."""
    m = ind.macd(close, fast, slow, signal)
    sig = np.sign(m["macd"] - m["signal"]).fillna(0).astype("int64")
    return sig.rename("signal")


def bollinger_breakout(close: pd.Series, window: int = 20, num_std: float = 2.0) -> pd.Series:
    """Breakout: +1 when close pushes above the upper band, -1 below the lower band."""
    bb = ind.bollinger(close, window, num_std)
    sig = pd.Series(0, index=close.index, dtype="int64")
    sig[close > bb["upper"]] = 1
    sig[close < bb["lower"]] = -1
    return sig.rename("signal")


def to_position(signal: pd.Series, *, allow_short: bool = False, hold: bool = True) -> pd.Series:
    """Convert a signal Series into a target position series.

    - hold=True forward-fills the last non-zero signal (stay in the trade until flipped).
    - allow_short=False clamps shorts to flat (long-only).
    """
    pos = signal.copy().astype("float64")
    if hold:
        pos = pos.replace(0, np.nan).ffill().fillna(0.0)
    if not allow_short:
        pos = pos.clip(lower=0.0)
    return pos.rename("position")
