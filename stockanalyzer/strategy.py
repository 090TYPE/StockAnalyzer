"""Strategies map price history to a target-position series.

A Strategy is a thin composition of signals + position sizing. Each returns a
float Series of target positions (e.g. 0.0 flat, 1.0 fully long, -1.0 short)
aligned to the price index. BuyAndHold is included as the honest benchmark every
backtest should be compared against.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from . import signals as sig

__all__ = [
    "Strategy",
    "BuyAndHold",
    "RsiReversion",
    "MacdCross",
    "BollingerBreakout",
    "REGISTRY",
    "get",
]


class Strategy:
    """Base class. Subclasses implement `positions(df) -> pd.Series`."""

    name: str = "base"

    def positions(self, df: pd.DataFrame) -> pd.Series:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class BuyAndHold(Strategy):
    name: str = "buy_and_hold"

    def positions(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(1.0, index=df.index, name="position")


@dataclass
class RsiReversion(Strategy):
    period: int = 14
    low: float = 30.0
    high: float = 70.0
    allow_short: bool = False
    name: str = "rsi_reversion"

    def positions(self, df: pd.DataFrame) -> pd.Series:
        s = sig.rsi_reversion(df["close"], self.period, self.low, self.high)
        return sig.to_position(s, allow_short=self.allow_short, hold=True)


@dataclass
class MacdCross(Strategy):
    fast: int = 12
    slow: int = 26
    signal: int = 9
    allow_short: bool = False
    name: str = "macd_cross"

    def positions(self, df: pd.DataFrame) -> pd.Series:
        s = sig.macd_cross(df["close"], self.fast, self.slow, self.signal)
        return sig.to_position(s, allow_short=self.allow_short, hold=True)


@dataclass
class BollingerBreakout(Strategy):
    window: int = 20
    num_std: float = 2.0
    allow_short: bool = False
    name: str = "bollinger_breakout"

    def positions(self, df: pd.DataFrame) -> pd.Series:
        s = sig.bollinger_breakout(df["close"], self.window, self.num_std)
        return sig.to_position(s, allow_short=self.allow_short, hold=True)


REGISTRY: dict[str, type[Strategy]] = {
    "buy_and_hold": BuyAndHold,
    "rsi_reversion": RsiReversion,
    "macd_cross": MacdCross,
    "bollinger_breakout": BollingerBreakout,
}


def get(name: str, **kwargs) -> Strategy:
    """Instantiate a registered strategy by name."""
    if name not in REGISTRY:
        raise KeyError(f"Unknown strategy {name!r}. Available: {', '.join(REGISTRY)}")
    return REGISTRY[name](**kwargs)
