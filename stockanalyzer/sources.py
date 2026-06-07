"""Crypto data sources — analyze *any* coin.

Primary source is Binance public klines (full OHLCV, no API key, ~hundreds of
USDT pairs). For coins not listed on Binance we fall back to CoinGecko's OHLC
endpoint (covers thousands of coins, resolves by name/symbol, no volume).

Network access is isolated in `_http_get` so tests can monkeypatch it.
"""

from __future__ import annotations

import re

import pandas as pd

__all__ = ["load_crypto", "load_binance", "load_coingecko", "resolve_coingecko_id"]

BINANCE_URL = "https://api.binance.com/api/v3/klines"
COINGECKO = "https://api.coingecko.com/api/v3"

# CoinGecko OHLC only accepts these day windows.
_CG_DAYS = [1, 7, 14, 30, 90, 180, 365]


def _http_get(url: str, params: dict) -> object:
    """Thin wrapper around requests.get returning parsed JSON. Patchable in tests."""
    import requests

    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    return resp.json()


def _clean_symbol(query: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", query).upper()


def load_binance(query: str, interval: str = "1d", limit: int = 500, vs: str = "USDT") -> pd.DataFrame:
    """Load OHLCV from Binance klines. `query` may be 'BTC', 'btc', or 'BTCUSDT'."""
    base = _clean_symbol(query)
    symbol = base if base.endswith(vs) else base + vs
    rows = _http_get(
        BINANCE_URL,
        {"symbol": symbol, "interval": interval, "limit": min(limit, 1000)},
    )
    if not rows:
        raise ValueError(f"Binance returned no data for {symbol!r}.")
    df = pd.DataFrame(
        rows,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbav", "tqav", "ignore",
        ],
    )
    out = df[["open", "high", "low", "close", "volume"]].astype("float64")
    out.index = pd.to_datetime(df["open_time"], unit="ms")
    out.index.name = "date"
    return out


def resolve_coingecko_id(query: str) -> str:
    """Resolve a free-text coin name/symbol to a CoinGecko coin id."""
    data = _http_get(f"{COINGECKO}/search", {"query": query})
    coins = data.get("coins", []) if isinstance(data, dict) else []
    if not coins:
        raise ValueError(f"CoinGecko found no coin matching {query!r}.")
    return coins[0]["id"]


def load_coingecko(query: str, limit: int = 500, vs: str = "usd") -> pd.DataFrame:
    """Load OHLC from CoinGecko (no volume) for any coin resolvable by name/symbol."""
    coin_id = query if "-" in query and query.islower() else resolve_coingecko_id(query)
    days = min(_CG_DAYS, key=lambda d: abs(d - min(limit, 365)))
    rows = _http_get(
        f"{COINGECKO}/coins/{coin_id}/ohlc",
        {"vs_currency": vs, "days": days},
    )
    if not rows:
        raise ValueError(f"CoinGecko returned no OHLC for {coin_id!r}.")
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])
    out = df[["open", "high", "low", "close"]].astype("float64")
    out["volume"] = float("nan")  # CoinGecko OHLC carries no volume
    out.index = pd.to_datetime(df["time"], unit="ms")
    out.index.name = "date"
    return out


def load_crypto(query: str, interval: str = "1d", limit: int = 500, vs: str = "USDT") -> pd.DataFrame:
    """Load OHLCV for any coin: try Binance first, fall back to CoinGecko.

    Returns a DataFrame indexed by datetime with lower-case OHLCV columns.
    """
    try:
        return load_binance(query, interval=interval, limit=limit, vs=vs)
    except Exception:
        # Broad fallback for coins not on Binance (or transient API errors).
        return load_coingecko(query, limit=limit, vs=vs.lower().replace("usdt", "usd"))
