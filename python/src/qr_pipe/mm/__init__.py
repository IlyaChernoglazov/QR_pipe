"""Market-making research data layer.

00_data_check owns data quality: feature ensuring, the quick_check gate,
per-day label-consistency validation and the checked-universe manifest.
Downstream notebooks (06 regimes, 07 sampling clocks) load the universe via
checks.load_universe and never recompute quality.
"""
from . import checks, clocks, data, midpath, sample, tape, vol, volcore
from .config import MMConfig
from .midpath import MidPath
from .tape import RawTape

__all__ = [
    "MMConfig",
    "checks",
    "clocks",
    "data",
    "midpath",
    "MidPath",
    "RawTape",
    "sample",
    "tape",
    "vol",
    "volcore",
]
