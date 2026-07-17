# StockAnalyzer

[![CI](https://github.com/090TYPE/StockAnalyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/090TYPE/StockAnalyzer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Technical analysis of stocks & crypto — indicators (RSI, MACD, Bollinger Bands),
annotated candlestick charts, and rule-based **strategy backtesting** with honest
performance metrics.

> Status: 🚧 v0.2 — core pipeline + **any-coin crypto data** + **Telegram bot**.

## Screenshots

| Annotated candlestick chart | Strategy backtest vs buy & hold |
|:---:|:---:|
| ![Candlestick chart with Bollinger, RSI and MACD](screenshots/chart-btc.png) | ![Backtest equity curve with drawdown](screenshots/backtest-equity.png) |
| `stockanalyzer chart btc --crypto --interval 4h` | `stockanalyzer backtest AAPL --strategy macd_cross` |

## Pipeline

```
data.load() → indicators → signals → strategy → backtest → metrics / charts
```

Every layer takes and returns a pandas `DataFrame`/`Series` indexed by datetime, so
the layers compose and each one is testable in isolation.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

## CLI

```powershell
# Stocks (yfinance)
stockanalyzer analyze AAPL --start 2023-01-01
stockanalyzer backtest AAPL --strategy macd_cross --out aapl_equity.png

# Any coin (--crypto: Binance, with CoinGecko fallback)
stockanalyzer analyze btc --crypto
stockanalyzer compare sol --crypto
stockanalyzer chart eth --crypto --interval 4h --out eth.png
```

`analyze` prints indicator readings **plus a BULLISH/NEUTRAL/BEARISH verdict**,
`chart` saves an annotated candlestick PNG (Bollinger overlay + RSI/MACD panels),
`backtest` runs one strategy and prints metrics, and `compare` ranks every strategy
by Sharpe. Add `--crypto` to analyze *any* coin by name/symbol.

## Telegram bot

Analyze any coin from your phone. Get a token from [@BotFather](https://t.me/BotFather),
then:

```powershell
$env:TELEGRAM_BOT_TOKEN = "123456:ABC-..."   # or copy .env.example -> .env
stockanalyzer bot
```

Bot commands:

| Command | What it does |
|---|---|
| `/analyze <coin> [interval]` | Indicator snapshot + verdict |
| `/chart <coin> [interval]` | Annotated candlestick image |
| `/backtest <coin> [strategy]` | Strategy metrics |
| `/compare <coin>` | Rank all strategies by Sharpe |

A plain message like `btc` or `solana` is treated as `/analyze`. Data is fetched
from Binance (full OHLCV) with an automatic CoinGecko fallback for coins not listed
there, so virtually **any coin** works.

## Library

```python
from stockanalyzer import data, backtest, strategy

df = data.load("AAPL", start="2022-01-01")
res = backtest.run(df, strategy.MacdCross(), cost_bps=2, slippage_bps=1)
print(res.stats)            # total_return, cagr, sharpe, sortino, max_drawdown, ...
print(res.trades.head())    # per-trade log
```

## Strategies

| Name | Idea |
|---|---|
| `buy_and_hold` | Benchmark — always long. |
| `rsi_reversion` | Buy oversold (RSI<30), sell overbought (RSI>70). |
| `macd_cross` | Long when MACD line is above its signal line. |
| `bollinger_breakout` | Long on breaks above the upper band, short below the lower. |

## Design notes

- **No look-ahead bias.** A position decided on bar *t* is applied to the return of
  bar *t+1* (`position.shift(1)` in `backtest.run`). A dedicated test enforces this.
- **Costs.** Commission + slippage (basis points) are charged on every change in
  position.
- **Annualization.** Metrics use 252 periods/year for daily stock data, 365 for
  24/7 crypto (`--interval` ending in `h` or containing `-` switches to crypto).
- **Indicators in pure pandas** for transparency and testability; a `ta-lib` backend
  can be added later behind the same API.

## Tests

```powershell
pytest
```

Covers indicator correctness, the no-look-ahead guarantee, backtest math, and
metrics on synthetic curves with known answers.
