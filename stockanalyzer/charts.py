"""Charting with mplfinance: annotated candlesticks and equity/drawdown plots.

These helpers are import-safe even if a headless backend is needed; matplotlib is
imported lazily inside the functions so the rest of the package has no hard GUI dep.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import indicators as ind

__all__ = ["price_chart", "equity_chart"]


def _ohlc(df: pd.DataFrame) -> pd.DataFrame:
    """Rename to mplfinance's expected Title-case OHLCV columns."""
    cols = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
    present = {k: v for k, v in cols.items() if k in df.columns}
    return df.rename(columns=present)[list(present.values())]


def price_chart(
    df: pd.DataFrame,
    *,
    title: str = "Price",
    save: str | Path | None = None,
    show: bool = False,
):
    """Candlestick chart with Bollinger overlay and RSI/MACD sub-panels."""
    import mplfinance as mpf

    close = df["close"]
    bb = ind.bollinger(close)
    rsi = ind.rsi(close)
    macd = ind.macd(close)

    addplots = [
        mpf.make_addplot(bb["upper"], color="grey", width=0.7),
        mpf.make_addplot(bb["lower"], color="grey", width=0.7),
        mpf.make_addplot(bb["mid"], color="blue", width=0.7),
        mpf.make_addplot(rsi, panel=1, color="purple", ylabel="RSI"),
        mpf.make_addplot(macd["macd"], panel=2, color="black", ylabel="MACD"),
        mpf.make_addplot(macd["signal"], panel=2, color="red"),
        mpf.make_addplot(macd["hist"], panel=2, type="bar", color="grey", alpha=0.5),
    ]

    kwargs = dict(
        type="candle",
        style="yahoo",
        addplot=addplots,
        title=title,
        volume=False,
        figsize=(13, 9),
        panel_ratios=(3, 1, 1),
        warn_too_much_data=10_000,
    )
    if save is not None:
        kwargs["savefig"] = dict(fname=str(save), dpi=120, bbox_inches="tight")

    mpf.plot(_ohlc(df), **kwargs)
    if show:
        import matplotlib.pyplot as plt

        plt.show()


def equity_chart(
    result,
    *,
    benchmark=None,
    title: str = "Equity curve",
    save: str | Path | None = None,
    show: bool = False,
):
    """Plot strategy equity + drawdown, optionally against a benchmark equity Series."""
    import matplotlib.pyplot as plt

    equity = result.equity
    peak = equity.cummax()
    dd = equity / peak - 1.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(12, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot(equity.index, equity.values, label="strategy", color="tab:blue")
    if benchmark is not None:
        ax1.plot(benchmark.index, benchmark.values, label="buy & hold", color="tab:grey", alpha=0.8)
    ax1.set_ylabel("Equity (x)")
    ax1.set_title(title)
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.fill_between(dd.index, dd.values, 0.0, color="tab:red", alpha=0.4)
    ax2.set_ylabel("Drawdown")
    ax2.grid(alpha=0.3)
    fig.tight_layout()

    if save is not None:
        fig.savefig(str(save), dpi=120, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
