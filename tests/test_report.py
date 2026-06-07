import numpy as np
import pandas as pd

from stockanalyzer import report


def _df(prices):
    idx = pd.date_range("2024-01-01", periods=len(prices), freq="D")
    p = pd.Series(prices, index=idx, dtype="float64")
    return pd.DataFrame({"open": p, "high": p * 1.01, "low": p * 0.99, "close": p, "volume": 1.0})


def test_uptrend_is_bullish():
    df = _df(np.linspace(100, 200, 80))
    rep = report.analyze(df, "TEST")
    assert rep.verdict == "BULLISH"
    assert rep.score > 0


def test_downtrend_is_bearish():
    df = _df(np.linspace(200, 100, 80))
    rep = report.analyze(df, "TEST")
    assert rep.verdict == "BEARISH"
    assert rep.score < 0


def test_format_report_contains_verdict_and_name():
    df = _df(np.linspace(100, 200, 80))
    rep = report.analyze(df, "BTC")
    text = report.format_report(rep)
    assert "BTC" in text
    assert rep.verdict in text
    assert "Signals" in text
