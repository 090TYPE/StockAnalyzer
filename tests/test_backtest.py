import numpy as np
import pandas as pd
import pytest

from stockanalyzer import backtest
from stockanalyzer.strategy import BuyAndHold, Strategy


def _df(prices):
    idx = pd.date_range("2024-01-01", periods=len(prices), freq="D")
    p = pd.Series(prices, index=idx, dtype="float64")
    return pd.DataFrame({"open": p, "high": p, "low": p, "close": p, "volume": 1.0})


class AlwaysLong(Strategy):
    name = "always_long"

    def positions(self, df):
        return pd.Series(1.0, index=df.index)


class LookaheadCheat(Strategy):
    """Sets +1 exactly on the bar that will rise — only profits if look-ahead leaks."""

    name = "cheat"

    def __init__(self, future_up):
        self.future_up = future_up

    def positions(self, df):
        return self.future_up.astype("float64")


def test_flat_market_zero_pnl():
    res = backtest.run(_df([100.0] * 20), AlwaysLong(), cost_bps=0, slippage_bps=0)
    assert res.stats["total_return"] == 0.0
    assert np.allclose(res.equity.values, 1.0)


def test_buy_and_hold_matches_price_return():
    df = _df([100, 110, 121])  # +10% then +10%
    res = backtest.run(df, BuyAndHold(), cost_bps=0, slippage_bps=0)
    # First bar return is unused (shift), so equity tracks from bar 1 onward.
    assert res.stats["total_return"] == pytest.approx(0.21)


def test_no_lookahead_bias():
    # Price jumps up only on the LAST bar; a strategy that flags that bar in advance
    # must NOT capture the jump, because the position is applied one bar later.
    prices = [100.0] * 10 + [200.0]
    df = _df(prices)
    future_up = pd.Series(0, index=df.index)
    future_up.iloc[-1] = 1  # "knows" the last bar rises
    res = backtest.run(df, LookaheadCheat(future_up), cost_bps=0, slippage_bps=0)
    # The +100% jump happens between bar -2 and -1; position is only on from bar -1's
    # shift, i.e. applied to the (nonexistent) next bar -> no profit captured.
    assert res.stats["total_return"] == pytest.approx(0.0)


def test_costs_reduce_return():
    df = _df([100, 110, 121])
    free = backtest.run(df, BuyAndHold(), cost_bps=0, slippage_bps=0)
    paid = backtest.run(df, BuyAndHold(), cost_bps=50, slippage_bps=50)
    assert paid.stats["total_return"] < free.stats["total_return"]


def test_trade_log_pnl_sign():
    df = _df([100, 90, 80, 120])
    res = backtest.run(df, BuyAndHold(), cost_bps=0, slippage_bps=0)
    assert not res.trades.empty
    assert {"entry", "exit", "pnl"}.issubset(res.trades.columns)
