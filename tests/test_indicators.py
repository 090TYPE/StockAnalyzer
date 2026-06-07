import numpy as np
import pandas as pd
import pytest

from stockanalyzer import indicators as ind


@pytest.fixture
def close():
    # Deterministic gently trending series.
    return pd.Series(
        [10, 11, 10.5, 11.5, 12, 11.8, 12.5, 13, 12.7, 13.5, 14, 13.8, 14.5, 15, 14.7, 15.5],
        index=pd.date_range("2024-01-01", periods=16, freq="D"),
        name="close",
    )


def test_sma_matches_manual(close):
    s = ind.sma(close, 3)
    assert np.isnan(s.iloc[0]) and np.isnan(s.iloc[1])
    assert s.iloc[2] == pytest.approx((10 + 11 + 10.5) / 3)


def test_ema_first_valid_equals_first_price(close):
    e = ind.ema(close, 5)
    # adjust=False EMA seeds with the first observation.
    assert e.iloc[0] == pytest.approx(close.iloc[0])


def test_rsi_bounds_and_warmup(close):
    r = ind.rsi(close, 14)
    assert r.iloc[:14].isna().all()
    valid = r.dropna()
    assert ((valid >= 0) & (valid <= 100)).all()


def test_rsi_all_gains_is_100():
    rising = pd.Series(np.arange(1, 40, dtype="float64"))
    r = ind.rsi(rising, 14).dropna()
    assert (r > 99.9).all()


def test_macd_hist_is_macd_minus_signal(close):
    m = ind.macd(close)
    assert np.allclose((m["macd"] - m["signal"]).values, m["hist"].values, equal_nan=True)


def test_bollinger_mid_is_sma_and_bands_ordered(close):
    bb = ind.bollinger(close, 5, 2)
    pd.testing.assert_series_equal(bb["mid"], ind.sma(close, 5), check_names=False)
    valid = bb.dropna()
    assert (valid["upper"] >= valid["mid"]).all()
    assert (valid["mid"] >= valid["lower"]).all()


def test_add_indicators_columns(close):
    df = pd.DataFrame({"close": close, "high": close + 0.5, "low": close - 0.5})
    out = ind.add_indicators(df)
    for col in ["sma_20", "rsi_14", "macd", "bb_upper", "atr_14"]:
        assert col in out.columns
