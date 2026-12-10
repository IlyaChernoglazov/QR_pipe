"""Lazy, partition-aware research access to qr_pipe stores."""

from . import arb, backtest, funding, ml, sim
from .research import MissingDataError, add_forward_returns, catalog, load, quality
from .sim import load_run, metrics, vector_backtest

__all__ = [
    "MissingDataError",
    "add_forward_returns",
    "arb",
    "backtest",
    "catalog",
    "load",
    "load_run",
    "metrics",
    "ml",
    "quality",
    "sim",
    "vector_backtest",
]
