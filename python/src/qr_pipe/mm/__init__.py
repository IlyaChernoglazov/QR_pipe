"""Market-making research: fair value + markout-based alpha selection.

Fair value is an independent module (F_t = E[m_{t+h}|info_t]); alphas are
judged ONLY by markouts of hypothetical quotes F +/- delta. Fair value must
never see queue position, inventory or our order's fills.
"""
from . import alphas, checks, data, decisions, evaluate, fairvalue, markout, selection, tape
from .config import MMConfig
from .evaluate import eval_fvs_on_day
from .fairvalue import CatBoostFV, LinearFV, MidFV, StoikovFV, WeightedMidFV, load_fv, save_fv
from .markout import MidPath, combine, day_sums, duration_ns, quote_markouts
from .tape import FillTable, RawTape, build_fill_table

__all__ = [
    "MMConfig",
    "alphas",
    "build_fill_table",
    "CatBoostFV",
    "checks",
    "combine",
    "data",
    "day_sums",
    "decisions",
    "duration_ns",
    "eval_fvs_on_day",
    "evaluate",
    "fairvalue",
    "FillTable",
    "LinearFV",
    "load_fv",
    "markout",
    "MidFV",
    "MidPath",
    "quote_markouts",
    "RawTape",
    "save_fv",
    "selection",
    "StoikovFV",
    "tape",
    "WeightedMidFV",
]
