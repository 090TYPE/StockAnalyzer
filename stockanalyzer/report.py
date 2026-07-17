"""Human-readable analysis report shared by the CLI and the Telegram bot.

`analyze()` turns a price DataFrame into a structured verdict (BULLISH / NEUTRAL /
BEARISH) with the reasons behind it; `format_report()` renders that as Markdown text
suitable for both a terminal and a Telegram message.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from . import indicators as ind

__all__ = ["Report", "analyze", "format_report"]


@dataclass
class Report:
    name: str
    asof: str
    close: float
    rsi: float
    macd: float
    macd_signal: float
    bb_pctb: float
    sma_20: float
    verdict: str
    score: float
    reasons: list[str] = field(default_factory=list)


def analyze(df: pd.DataFrame, name: str) -> Report:
    """Score the latest bar across trend / momentum / mean-reversion signals."""
    d = ind.add_indicators(df)
    last = d.iloc[-1]
    close = float(last["close"])
    score = 0.0
    reasons: list[str] = []

    # Trend
    if close > last["sma_20"]:
        score += 1
        reasons.append("Price above SMA20 - uptrend")
    else:
        score -= 1
        reasons.append("Price below SMA20 - downtrend")
    if last["ema_12"] > last["ema_26"]:
        score += 1
        reasons.append("EMA12 > EMA26 - bullish trend")
    else:
        score -= 1
        reasons.append("EMA12 < EMA26 - bearish trend")

    # Momentum (RSI)
    rsi = float(last["rsi_14"])
    if rsi < 30:
        score += 1
        reasons.append(f"RSI {rsi:.0f} - oversold, bounce potential")
    elif rsi > 70:
        score -= 1
        reasons.append(f"RSI {rsi:.0f} - overbought, pullback risk")
    else:
        reasons.append(f"RSI {rsi:.0f} - neutral")

    # MACD
    if last["macd"] > last["macd_signal"]:
        score += 1
        reasons.append("MACD above signal - bullish momentum")
    else:
        score -= 1
        reasons.append("MACD below signal - bearish momentum")

    # Bollinger position
    pctb = float(last["bb_pctb"])
    if pctb > 1:
        score -= 0.5
        reasons.append("Above upper Bollinger band - stretched")
    elif pctb < 0:
        score += 0.5
        reasons.append("Below lower Bollinger band - stretched")

    verdict = "BULLISH" if score >= 2 else "BEARISH" if score <= -2 else "NEUTRAL"

    return Report(
        name=name,
        asof=str(d.index[-1].date()),
        close=close,
        rsi=rsi,
        macd=float(last["macd"]),
        macd_signal=float(last["macd_signal"]),
        bb_pctb=pctb,
        sma_20=float(last["sma_20"]),
        verdict=verdict,
        score=score,
        reasons=reasons,
    )


_EMOJI = {"BULLISH": "🟢", "BEARISH": "🔴", "NEUTRAL": "🟡"}


def format_report(r: Report) -> str:
    """Render a Report as Markdown (works in terminal and Telegram)."""
    lines = [
        f"*{r.name}* - {_EMOJI.get(r.verdict, '')} *{r.verdict}*  (score {r.score:+.1f})",
        f"_as of {r.asof}_",
        "",
        f"Price: `{r.close:,.4f}`",
        f"RSI(14): `{r.rsi:.1f}`   MACD: `{r.macd:+.4f}` vs `{r.macd_signal:+.4f}`",
        f"%B: `{r.bb_pctb:.2f}`   SMA20: `{r.sma_20:,.4f}`",
        "",
        "*Signals:*",
    ]
    lines += [f"• {reason}" for reason in r.reasons]
    return "\n".join(lines)
