"""Command-line interface for StockAnalyzer.

Subcommands:
  analyze    print latest indicator readings for a ticker
  chart      save an annotated candlestick chart (PNG)
  backtest   run one strategy and print metrics (+ optional equity PNG)
  compare    backtest every registered strategy and rank by Sharpe
"""

from __future__ import annotations

import argparse
import sys

from . import backtest, charts, data, indicators, report, sources
from . import metrics as m
from . import strategy as strat


def _periods(args) -> int:
    if getattr(args, "crypto", False):
        return m.PERIODS_CRYPTO
    return m.PERIODS_CRYPTO if "-" in args.interval or args.interval.endswith("h") else m.PERIODS_DAILY


def _load(args) -> "pd.DataFrame":  # noqa: F821
    if getattr(args, "crypto", False):
        return sources.load_crypto(args.ticker, interval=args.interval)
    return data.load(args.ticker, start=args.start, end=args.end, interval=args.interval)


def _fmt(stats: dict[str, float]) -> str:
    order = [
        "total_return", "cagr", "volatility", "sharpe", "sortino",
        "max_drawdown", "num_trades", "win_rate", "profit_factor",
    ]
    lines = []
    for k in order:
        if k in stats:
            v = stats[k]
            pct = k in {"total_return", "cagr", "volatility", "max_drawdown", "win_rate"}
            lines.append(f"  {k:<14} {v*100:8.2f}%" if pct else f"  {k:<14} {v:8.3f}")
    return "\n".join(lines)


def cmd_analyze(args) -> int:
    df = _load(args)
    rep = report.analyze(df, args.ticker.upper())
    print(f"{rep.name}  @ {rep.asof}  close={rep.close:,.4f}")
    print(f"  verdict      {rep.verdict}  (score {rep.score:+.1f})")
    print(f"  rsi_14       {rep.rsi:.2f}")
    print(f"  macd         {rep.macd:+.4f}  signal {rep.macd_signal:+.4f}")
    print(f"  bb_pctb      {rep.bb_pctb:.4f}")
    print("  signals:")
    for reason in rep.reasons:
        print(f"    - {reason}")
    return 0


def cmd_chart(args) -> int:
    df = _load(args)
    out = args.out or f"{args.ticker}_chart.png"
    charts.price_chart(df, title=f"{args.ticker} ({args.interval})", save=out)
    print(f"Saved {out}")
    return 0


def cmd_backtest(args) -> int:
    df = _load(args)
    strategy = strat.get(args.strategy)
    res = backtest.run(
        df, strategy,
        cost_bps=args.cost_bps, slippage_bps=args.slippage_bps,
        periods_per_year=_periods(args),
    )
    print(f"{args.ticker}  strategy={args.strategy}")
    print(_fmt(res.stats))
    if args.out:
        bench = backtest.run(df, strat.BuyAndHold(), periods_per_year=_periods(args))
        charts.equity_chart(res, benchmark=bench.equity, title=f"{args.ticker} — {args.strategy}", save=args.out)
        print(f"Saved {args.out}")
    return 0


def cmd_compare(args) -> int:
    df = _load(args)
    ppy = _periods(args)
    rows = []
    for name in strat.REGISTRY:
        res = backtest.run(df, strat.get(name), cost_bps=args.cost_bps, slippage_bps=args.slippage_bps, periods_per_year=ppy)
        rows.append((name, res.stats))
    rows.sort(key=lambda r: r[1].get("sharpe", 0.0), reverse=True)
    print(f"{args.ticker}  ({args.interval})  ranked by Sharpe")
    print(f"  {'strategy':<20}{'total':>10}{'cagr':>9}{'sharpe':>9}{'maxDD':>9}")
    for name, s in rows:
        print(f"  {name:<20}{s['total_return']*100:9.1f}%{s['cagr']*100:8.1f}%{s['sharpe']:9.2f}{s['max_drawdown']*100:8.1f}%")
    return 0


def cmd_bot(args) -> int:
    from . import bot

    bot.run(token=args.token)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="stockanalyzer", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp):
        sp.add_argument("ticker")
        sp.add_argument("--start")
        sp.add_argument("--end")
        sp.add_argument("--interval", default="1d")
        sp.add_argument(
            "--crypto",
            action="store_true",
            help="load any coin via Binance/CoinGecko instead of yfinance",
        )

    a = sub.add_parser("analyze", help="latest indicator readings")
    common(a)
    a.set_defaults(func=cmd_analyze)

    c = sub.add_parser("chart", help="save annotated candlestick PNG")
    common(c)
    c.add_argument("--out")
    c.set_defaults(func=cmd_chart)

    b = sub.add_parser("backtest", help="run one strategy")
    common(b)
    b.add_argument("--strategy", default="macd_cross", choices=list(strat.REGISTRY))
    b.add_argument("--cost-bps", type=float, default=2.0, dest="cost_bps")
    b.add_argument("--slippage-bps", type=float, default=1.0, dest="slippage_bps")
    b.add_argument("--out")
    b.set_defaults(func=cmd_backtest)

    cmp = sub.add_parser("compare", help="rank all strategies")
    common(cmp)
    cmp.add_argument("--cost-bps", type=float, default=2.0, dest="cost_bps")
    cmp.add_argument("--slippage-bps", type=float, default=1.0, dest="slippage_bps")
    cmp.set_defaults(func=cmd_compare)

    bot = sub.add_parser("bot", help="run the Telegram bot (analyze any coin)")
    bot.add_argument("--token", help="bot token (else uses TELEGRAM_BOT_TOKEN env var)")
    bot.set_defaults(func=cmd_bot)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except Exception as exc:  # surface clean errors to the shell
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
