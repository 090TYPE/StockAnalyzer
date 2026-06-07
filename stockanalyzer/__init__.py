"""StockAnalyzer — technical analysis of stocks/crypto.

Pipeline: data.load() -> indicators -> signals -> strategy -> backtest -> metrics/charts.
"""

__version__ = "0.1.0"

from . import (
    backtest,
    charts,
    data,
    indicators,
    metrics,
    report,
    signals,
    sources,
    strategy,
)

__all__ = [
    "data",
    "sources",
    "indicators",
    "signals",
    "strategy",
    "backtest",
    "metrics",
    "report",
    "charts",
    "__version__",
]
