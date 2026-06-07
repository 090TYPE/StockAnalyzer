import numpy as np
import pandas as pd
import pytest

from stockanalyzer import metrics as m


def _returns(vals):
    return pd.Series(vals, index=pd.date_range("2024-01-01", periods=len(vals), freq="D"), dtype="float64")


def test_total_return_compounds():
    r = _returns([0.1, 0.1])  # 1.1 * 1.1 = 1.21
    assert m.total_return(r) == pytest.approx(0.21)


def test_zero_returns_zero_metrics():
    r = _returns([0.0] * 10)
    assert m.total_return(r) == 0.0
    assert m.sharpe(r) == 0.0
    assert m.max_drawdown(r) == 0.0


def test_max_drawdown_known_curve():
    # +50% then -50%: equity 1 -> 1.5 -> 0.75, drawdown = 0.75/1.5 - 1 = -0.5
    r = _returns([0.5, -0.5])
    assert m.max_drawdown(r) == pytest.approx(-0.5)


def test_sharpe_positive_for_steady_gains():
    r = _returns([0.01] * 50)
    # zero volatility -> guarded to 0.0
    assert m.sharpe(r) == 0.0
    noisy = _returns(list(np.array([0.01, 0.02, 0.005, 0.015] * 10)))
    assert m.sharpe(noisy) > 0


def test_summary_includes_trade_stats():
    r = _returns([0.01, -0.01, 0.02])
    trades = pd.DataFrame({"pnl": [0.05, -0.02, 0.03]})
    s = m.summary(r, trades=trades)
    assert s["num_trades"] == 3
    assert s["win_rate"] == pytest.approx(2 / 3)
    assert s["profit_factor"] == pytest.approx(0.08 / 0.02)
