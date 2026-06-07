import pandas as pd
import pytest

from stockanalyzer import sources


def _binance_rows(n=5):
    # [open_time, open, high, low, close, volume, close_time, ...11 more]
    base = 1_700_000_000_000
    rows = []
    for i in range(n):
        rows.append([
            base + i * 86_400_000, "100", "110", "90", str(100 + i), "12.5",
            base + i * 86_400_000 + 1, "0", 0, "0", "0", "0",
        ])
    return rows


def test_load_binance_parses_ohlcv(monkeypatch):
    monkeypatch.setattr(sources, "_http_get", lambda url, params: _binance_rows())
    df = sources.load_binance("btc")
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 5
    assert df["close"].iloc[-1] == 104.0
    assert isinstance(df.index, pd.DatetimeIndex)


def test_load_binance_symbol_normalization(monkeypatch):
    seen = {}

    def fake(url, params):
        seen["symbol"] = params["symbol"]
        return _binance_rows(2)

    monkeypatch.setattr(sources, "_http_get", fake)
    sources.load_binance("eth")
    assert seen["symbol"] == "ETHUSDT"
    sources.load_binance("SOLUSDT")
    assert seen["symbol"] == "SOLUSDT"


def test_load_coingecko_resolves_and_parses(monkeypatch):
    calls = {"n": 0}

    def fake(url, params):
        calls["n"] += 1
        if url.endswith("/search"):
            return {"coins": [{"id": "bitcoin"}]}
        return [[1_700_000_000_000 + i * 86_400_000, 100, 110, 90, 100 + i] for i in range(4)]

    monkeypatch.setattr(sources, "_http_get", fake)
    df = sources.load_coingecko("bitcoin-ish-name")
    assert "close" in df.columns
    assert df["volume"].isna().all()  # CoinGecko OHLC has no volume
    assert len(df) == 4


def test_load_crypto_falls_back_to_coingecko(monkeypatch):
    def fail_binance(query, **kw):
        raise ValueError("not listed")

    called = {"cg": False}

    def fake_cg(query, **kw):
        called["cg"] = True
        return pd.DataFrame({"close": [1.0]})

    monkeypatch.setattr(sources, "load_binance", fail_binance)
    monkeypatch.setattr(sources, "load_coingecko", fake_cg)
    sources.load_crypto("obscurecoin")
    assert called["cg"] is True
