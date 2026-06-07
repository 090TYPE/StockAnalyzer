"""Market data loading via yfinance with an on-disk parquet cache.

The cache is keyed by (ticker, interval) and stored under data/cache/. This keeps
repeated analysis fast and avoids hitting yfinance rate limits. Network access is
isolated here so the rest of the package can be tested with plain DataFrames.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

__all__ = ["load", "normalize", "cache_path", "CACHE_DIR"]

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "cache"

_COLUMN_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
}


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def cache_path(ticker: str, interval: str) -> Path:
    return CACHE_DIR / f"{_safe(ticker)}__{_safe(interval)}.parquet"


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case OHLCV columns, sort by datetime index, drop empty rows.

    Handles yfinance's occasional MultiIndex columns (single-ticker downloads).
    """
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        # Single-ticker download -> flatten by taking the price-field level.
        out.columns = out.columns.get_level_values(0)
    out = out.rename(columns=_COLUMN_MAP)
    keep = [c for c in ["open", "high", "low", "close", "adj_close", "volume"] if c in out.columns]
    out = out[keep]
    out.index = pd.to_datetime(out.index)
    out.index.name = "date"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out.dropna(how="all")


def load(
    ticker: str,
    start: str | None = None,
    end: str | None = None,
    interval: str = "1d",
    *,
    use_cache: bool = True,
    refresh: bool = False,
) -> pd.DataFrame:
    """Load OHLCV history for `ticker`.

    Returns a DataFrame indexed by datetime with normalized lower-case columns.
    Uses a parquet cache unless `refresh=True`. Raises ValueError on empty results.
    """
    path = cache_path(ticker, interval)
    if use_cache and not refresh and path.exists():
        cached = pd.read_parquet(path)
        return _slice(cached, start, end)

    import yfinance as yf  # imported lazily so tests need no network/dep

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )
    if raw is None or raw.empty:
        raise ValueError(f"No data returned for ticker {ticker!r} (interval={interval!r}).")

    df = normalize(raw)
    if use_cache:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)
    return _slice(df, start, end)


def _slice(df: pd.DataFrame, start: str | None, end: str | None) -> pd.DataFrame:
    if start is not None:
        df = df[df.index >= pd.to_datetime(start)]
    if end is not None:
        df = df[df.index <= pd.to_datetime(end)]
    return df
