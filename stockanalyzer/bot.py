"""Telegram bot front-end for StockAnalyzer — analyze any coin from your phone.

Commands:
  /analyze <coin> [interval]      indicator snapshot + BULLISH/NEUTRAL/BEARISH verdict
  /chart   <coin> [interval]      annotated candlestick PNG
  /backtest <coin> [strategy]     run a strategy and return metrics
  /compare <coin>                 rank all strategies by Sharpe
Plain text (e.g. "btc") is treated as /analyze.

Run with:  TELEGRAM_BOT_TOKEN=... python -m stockanalyzer.bot
(or)        stockanalyzer bot --token ...
"""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from pathlib import Path

from . import backtest, charts, report, sources
from . import strategy as strat

log = logging.getLogger("stockanalyzer.bot")

HELP = (
    "*StockAnalyzer bot* — technical analysis for any coin.\n\n"
    "/analyze `<coin>` `[interval]` — indicator snapshot + verdict\n"
    "/chart `<coin>` `[interval]` — candlestick chart\n"
    "/backtest `<coin>` `[strategy]` — backtest metrics\n"
    "/compare `<coin>` — rank all strategies\n\n"
    "Strategies: " + ", ".join(strat.REGISTRY) + "\n"
    "Or just send a coin name like `btc` or `solana`."
)


async def _load(query: str, interval: str = "1d"):
    """Load crypto data off the event loop (requests is blocking)."""
    return await asyncio.to_thread(sources.load_crypto, query, interval)


def _ppy(interval: str) -> int:
    from . import metrics as m

    return m.PERIODS_DAILY if interval == "1d" else m.PERIODS_CRYPTO


async def cmd_start(update, context):
    await update.message.reply_markdown(HELP)


async def cmd_analyze(update, context):
    if not context.args:
        await update.message.reply_text("Usage: /analyze <coin> [interval]  e.g. /analyze btc")
        return
    query, interval = context.args[0], (context.args[1] if len(context.args) > 1 else "1d")
    msg = await update.message.reply_text(f"Analyzing {query.upper()}…")
    try:
        df = await _load(query, interval)
        rep = report.analyze(df, query.upper())
        await msg.edit_text(report.format_report(rep), parse_mode="Markdown")
    except Exception as exc:
        await msg.edit_text(f"⚠️ Couldn't analyze {query!r}: {exc}")


async def cmd_chart(update, context):
    if not context.args:
        await update.message.reply_text("Usage: /chart <coin> [interval]")
        return
    query, interval = context.args[0], (context.args[1] if len(context.args) > 1 else "1d")
    msg = await update.message.reply_text(f"Rendering {query.upper()} chart…")
    try:
        df = await _load(query, interval)
        path = Path(tempfile.gettempdir()) / f"sa_{query}_{interval}.png"
        await asyncio.to_thread(
            charts.price_chart, df, title=f"{query.upper()} ({interval})", save=path
        )
        with open(path, "rb") as fh:
            await update.message.reply_photo(fh, caption=f"{query.upper()} ({interval})")
        await msg.delete()
    except Exception as exc:
        await msg.edit_text(f"⚠️ Couldn't chart {query!r}: {exc}")


async def cmd_backtest(update, context):
    if not context.args:
        await update.message.reply_text("Usage: /backtest <coin> [strategy]")
        return
    query = context.args[0]
    name = context.args[1] if len(context.args) > 1 else "macd_cross"
    if name not in strat.REGISTRY:
        await update.message.reply_text(f"Unknown strategy. Choose: {', '.join(strat.REGISTRY)}")
        return
    msg = await update.message.reply_text(f"Backtesting {name} on {query.upper()}…")
    try:
        df = await _load(query)
        res = await asyncio.to_thread(
            backtest.run, df, strat.get(name), cost_bps=2.0, slippage_bps=1.0,
            periods_per_year=_ppy("1d"),
        )
        s = res.stats
        text = (
            f"*{query.upper()}* — `{name}`\n"
            f"Total: `{s['total_return']*100:.1f}%`   CAGR: `{s['cagr']*100:.1f}%`\n"
            f"Sharpe: `{s['sharpe']:.2f}`   Sortino: `{s['sortino']:.2f}`\n"
            f"Max DD: `{s['max_drawdown']*100:.1f}%`   Trades: `{int(s.get('num_trades', 0))}`"
        )
        await msg.edit_text(text, parse_mode="Markdown")
    except Exception as exc:
        await msg.edit_text(f"⚠️ Backtest failed for {query!r}: {exc}")


async def cmd_compare(update, context):
    if not context.args:
        await update.message.reply_text("Usage: /compare <coin>")
        return
    query = context.args[0]
    msg = await update.message.reply_text(f"Comparing strategies on {query.upper()}…")
    try:
        df = await _load(query)
        rows = []
        for name in strat.REGISTRY:
            res = await asyncio.to_thread(
                backtest.run, df, strat.get(name), cost_bps=2.0, slippage_bps=1.0,
                periods_per_year=_ppy("1d"),
            )
            rows.append((name, res.stats))
        rows.sort(key=lambda r: r[1]["sharpe"], reverse=True)
        lines = [f"*{query.upper()}* — ranked by Sharpe"]
        for name, s in rows:
            lines.append(
                f"`{name:<18}` tot `{s['total_return']*100:6.1f}%`  Sh `{s['sharpe']:5.2f}`"
            )
        await msg.edit_text("\n".join(lines), parse_mode="Markdown")
    except Exception as exc:
        await msg.edit_text(f"⚠️ Compare failed for {query!r}: {exc}")


async def on_text(update, context):
    """Treat a bare message as a coin to analyze."""
    text = (update.message.text or "").strip()
    if text:
        context.args = text.split()
        await cmd_analyze(update, context)


def build_app(token: str):
    """Build the python-telegram-bot Application with all handlers registered."""
    from telegram.ext import Application, CommandHandler, MessageHandler, filters

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler(["start", "help"], cmd_start))
    app.add_handler(CommandHandler("analyze", cmd_analyze))
    app.add_handler(CommandHandler("chart", cmd_chart))
    app.add_handler(CommandHandler("backtest", cmd_backtest))
    app.add_handler(CommandHandler("compare", cmd_compare))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    return app


def run(token: str | None = None) -> None:
    """Start long-polling. Token comes from arg or TELEGRAM_BOT_TOKEN env var."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("Set TELEGRAM_BOT_TOKEN (or pass --token) to run the bot.")
    app = build_app(token)
    log.info("Bot starting (long polling)…")
    app.run_polling()


if __name__ == "__main__":
    run()
