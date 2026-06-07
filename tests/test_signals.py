import numpy as np
import pandas as pd

from stockanalyzer import signals as sig


def _series(vals):
    return pd.Series(vals, index=pd.date_range("2024-01-01", periods=len(vals), freq="D"), dtype="float64")


def test_signal_values_are_ternary():
    close = _series(np.linspace(100, 80, 40))  # falling -> oversold eventually
    s = sig.rsi_reversion(close)
    assert set(s.unique()).issubset({-1, 0, 1})


def test_macd_cross_signflip():
    close = _series(list(np.linspace(100, 130, 30)) + list(np.linspace(130, 90, 30)))
    s = sig.macd_cross(close)
    assert (s == 1).any() and (s == -1).any()


def test_to_position_long_only_clamps_shorts():
    s = _series([0, 1, 0, -1, 0, -1]).astype("int64")
    pos = sig.to_position(s, allow_short=False, hold=True)
    assert (pos >= 0).all()


def test_to_position_hold_forward_fills():
    s = pd.Series([0, 1, 0, 0, -1, 0], dtype="int64")
    pos = sig.to_position(s, allow_short=True, hold=True)
    # After the +1 it holds until the -1 flips it.
    assert list(pos.values) == [0.0, 1.0, 1.0, 1.0, -1.0, -1.0]
