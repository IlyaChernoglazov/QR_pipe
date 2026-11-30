"""Alpha registry: candidate signals, all computed on packet-level features.

Each ``expr`` is a polars expression evaluated on the event-bar feature frame
BEFORE the decision grid as-of sampling (so it stays strictly causal). Cross
alphas (``family == "cross"``) carry ``expr = None``: they are computed at the
decision level by :func:`qr_pipe.mm.decisions.add_cross_alphas` from the other
family's MidPath.

Units: ``bid_px/ask_px/spread/microprice`` are int64 x1e8; ``mid`` and
``mid_change_*`` are float64 price units; ``*_ticks_*`` ideas columns are
already in ticks; l3 flow/count/qty columns are lots. The decision builder
injects a ``_tick_px`` float column (tick in price units) tick-dependent
expressions may use.
"""
from __future__ import annotations

from dataclasses import dataclass

import polars as pl

DIRECTIONAL = "directional"
CONDITIONING = "conditioning"


@dataclass(frozen=True)
class Alpha:
    name: str
    family: str  # obi | ofi | flow | queue | price | cross | cond
    kind: str  # directional | conditioning
    expr: pl.Expr | None  # None -> computed at decision level


def _z(col: str) -> pl.Expr:
    """Column filled forward/back with 0 for the imbalance-style ratios (null -> 0)."""
    return pl.col(col).fill_null(0.0)


def _ratio(num: pl.Expr, den: pl.Expr) -> pl.Expr:
    return pl.when(den > 0).then(num / den).otherwise(None)


# touch depth normaliser used by OFI / trade-flow alphas
_D = (pl.col("bid_qty") + pl.col("ask_qty")) / 2.0

# weighted 5-level OBI weights 0.5^(k-1)
_W = [0.5 ** (k - 1) for k in range(1, 6)]
_obi_w5_num = sum(w * (pl.col(f"bid_qty_{k}").fill_null(0) - pl.col(f"ask_qty_{k}").fill_null(0)) for k, w in zip(range(1, 6), _W))
_obi_w5_den = sum(w * (pl.col(f"bid_qty_{k}").fill_null(0) + pl.col(f"ask_qty_{k}").fill_null(0)) for k, w in zip(range(1, 6), _W))
_obi_l23_num = (pl.col("bid_qty_2") + pl.col("bid_qty_3") - pl.col("ask_qty_2") - pl.col("ask_qty_3")).fill_null(0)
_obi_l23_den = (pl.col("bid_qty_2") + pl.col("bid_qty_3") + pl.col("ask_qty_2") + pl.col("ask_qty_3")).fill_null(0)

ALPHAS: list[Alpha] = [
    # ---- order-book imbalance ----
    Alpha("obi_l1", "obi", DIRECTIONAL, pl.col("imb_l1")),
    Alpha("obi_l5", "obi", DIRECTIONAL, pl.col("imb_l5")),
    Alpha("obi_w5", "obi", DIRECTIONAL, _ratio(_obi_w5_num, _obi_w5_den)),
    Alpha("obi_l23", "obi", DIRECTIONAL, _ratio(_obi_l23_num, _obi_l23_den)),
    Alpha("skew_d1", "obi", DIRECTIONAL, pl.col("ideas_skew_1")),
    Alpha("skew_d2", "obi", DIRECTIONAL, pl.col("ideas_skew_2")),
    Alpha("skew_d4", "obi", DIRECTIONAL, pl.col("ideas_skew_4")),
    Alpha("skew_d8", "obi", DIRECTIONAL, pl.col("ideas_skew_8")),
    Alpha("decay_imb", "obi", DIRECTIONAL, pl.col("ideas_decay_imbalance")),
    # ---- order-flow imbalance (normalised by touch depth) ----
    Alpha("ofi_100ms", "ofi", DIRECTIONAL, _ratio(pl.col("ofi_sum_100ms"), _D)),
    Alpha("ofi_1s", "ofi", DIRECTIONAL, _ratio(pl.col("ofi_sum_1s"), _D)),
    Alpha("ofi_10s", "ofi", DIRECTIONAL, _ratio(pl.col("ofi_sum_10s"), _D)),
    Alpha("ofi_ema16", "ofi", DIRECTIONAL, _ratio(pl.col("ideas_event_ofi_ema_16"), _D)),
    # ---- trade flow ----
    Alpha("tfi_100ms", "flow", DIRECTIONAL, _ratio(pl.col("signed_volume_100ms"), _D)),
    Alpha("tfi_1s", "flow", DIRECTIONAL, _ratio(pl.col("signed_volume_1s"), _D)),
    Alpha("tfi_10s", "flow", DIRECTIONAL, _ratio(pl.col("signed_volume_10s"), _D)),
    Alpha("tsign_ema8", "flow", DIRECTIONAL, pl.col("ideas_trade_sign_ema_8")),
    Alpha("tsign_ema32", "flow", DIRECTIONAL, pl.col("ideas_trade_sign_ema_32")),
    Alpha("last_sign", "flow", DIRECTIONAL, pl.col("ideas_last_print_sign")),
    # ---- queue / l3 ----
    Alpha("touch_add_imb_1s", "queue", DIRECTIONAL,
          _ratio(pl.col("l3_bid_touch_add_qty_1s") - pl.col("l3_ask_touch_add_qty_1s"),
                 pl.col("l3_bid_touch_add_qty_1s") + pl.col("l3_ask_touch_add_qty_1s"))),
    Alpha("touch_cancel_imb_1s", "queue", DIRECTIONAL,
          _ratio(pl.col("l3_ask_touch_cancel_qty_1s") - pl.col("l3_bid_touch_cancel_qty_1s"),
                 pl.col("l3_ask_touch_cancel_qty_1s") + pl.col("l3_bid_touch_cancel_qty_1s"))),
    Alpha("qcount_imb_r1", "queue", DIRECTIONAL,
          _ratio(pl.col("l3_bid_queue_count_1") - pl.col("l3_ask_queue_count_1"),
                 pl.col("l3_bid_queue_count_1") + pl.col("l3_ask_queue_count_1"))),
    Alpha("head_age_imb", "queue", DIRECTIONAL,
          (pl.col("l3_bid_queue_head_age_ns_1").log1p() - pl.col("l3_ask_queue_head_age_ns_1").log1p())),
    Alpha("touch_fill_imb_1s", "queue", DIRECTIONAL,
          _ratio(pl.col("l3_ask_touch_fill_qty_1s") - pl.col("l3_bid_touch_fill_qty_1s"),
                 pl.col("l3_ask_touch_fill_qty_1s") + pl.col("l3_bid_touch_fill_qty_1s"))),
    # ---- price location / momentum ----
    Alpha("micro_dev", "price", DIRECTIONAL,
          (pl.col("microprice") / 1e8 - pl.col("mid")) / pl.col("_tick_px")),
    Alpha("mom_ema_16_64", "price", DIRECTIONAL, pl.col("ideas_event_ema_mid_ticks_diff_16_64")),
    Alpha("mid_vwap", "price", DIRECTIONAL, pl.col("ideas_mid_minus_last_vwap_ticks")),
    Alpha("book_slope4", "price", DIRECTIONAL, pl.col("ideas_side_vwap_diff_ticks_4")),
    Alpha("mom_1s", "price", DIRECTIONAL, pl.col("mid_change_1s") / pl.col("_tick_px")),
    Alpha("mom_10s", "price", DIRECTIONAL, pl.col("mid_change_10s") / pl.col("_tick_px")),
    # ---- cross-asset (decision level; expr=None) ----
    Alpha("xret_100ms", "cross", DIRECTIONAL, None),
    Alpha("xret_1s", "cross", DIRECTIONAL, None),
    Alpha("xret_5s", "cross", DIRECTIONAL, None),
    Alpha("basis_dev", "cross", DIRECTIONAL, None),
    # ---- conditioning (not in linear FV; used for buckets/toxicity) ----
    Alpha("rv_1s", "cond", CONDITIONING,
          pl.col("realized_var_1s").sqrt() * pl.col("mid") / pl.col("_tick_px")),
    Alpha("rv_10s", "cond", CONDITIONING,
          pl.col("realized_var_10s").sqrt() * pl.col("mid") / pl.col("_tick_px")),
    Alpha("vpin", "cond", CONDITIONING, pl.col("ideas_trade_signed_ema_ratio_32")),
    Alpha("trade_rate_1s", "cond", CONDITIONING, pl.col("trade_count_1s")),
    Alpha("spread_ticks", "cond", CONDITIONING, pl.col("spread") / 1e8 / pl.col("_tick_px")),
    Alpha("fleeting", "cond", CONDITIONING,
          (pl.col("l3_bid_cancel_fleeting_share_1s") + pl.col("l3_ask_cancel_fleeting_share_1s")) / 2.0),
    Alpha("cfr_touch", "cond", CONDITIONING,
          (pl.col("l3_bid_touch_cancel_fill_ratio_1s") + pl.col("l3_ask_touch_cancel_fill_ratio_1s")) / 2.0),
    Alpha("tod", "cond", CONDITIONING, pl.col("ideas_tod")),
]

BY_NAME = {a.name: a for a in ALPHAS}
DIRECTIONAL_NAMES = [a.name for a in ALPHAS if a.kind == DIRECTIONAL]
CONDITIONING_NAMES = [a.name for a in ALPHAS if a.kind == CONDITIONING]
PACKET_ALPHA_NAMES = [a.name for a in ALPHAS if a.expr is not None]

# raw feature columns the registry reads (for pruning loads)
SOURCE_COLUMNS = sorted({
    "imb_l1", "imb_l5",
    *(f"{s}_qty_{k}" for s in ("bid", "ask") for k in range(1, 6)),
    "ideas_skew_1", "ideas_skew_2", "ideas_skew_4", "ideas_skew_8", "ideas_decay_imbalance",
    "ofi_sum_100ms", "ofi_sum_1s", "ofi_sum_10s", "ideas_event_ofi_ema_16",
    "signed_volume_100ms", "signed_volume_1s", "signed_volume_10s",
    "ideas_trade_sign_ema_8", "ideas_trade_sign_ema_32", "ideas_last_print_sign",
    "l3_bid_touch_add_qty_1s", "l3_ask_touch_add_qty_1s",
    "l3_bid_touch_cancel_qty_1s", "l3_ask_touch_cancel_qty_1s",
    "l3_bid_queue_count_1", "l3_ask_queue_count_1",
    "l3_bid_queue_head_age_ns_1", "l3_ask_queue_head_age_ns_1",
    "l3_bid_touch_fill_qty_1s", "l3_ask_touch_fill_qty_1s",
    "microprice", "ideas_event_ema_mid_ticks_diff_16_64",
    "ideas_mid_minus_last_vwap_ticks", "ideas_side_vwap_diff_ticks_4",
    "mid_change_1s", "mid_change_10s", "realized_var_1s", "realized_var_10s",
    "ideas_trade_signed_ema_ratio_32", "trade_count_1s",
    "l3_bid_cancel_fleeting_share_1s", "l3_ask_cancel_fleeting_share_1s",
    "l3_bid_touch_cancel_fill_ratio_1s", "l3_ask_touch_cancel_fill_ratio_1s",
    "ideas_tod", "bid_qty", "ask_qty", "spread", "mid",
})


def add_alpha_columns(frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """Append all packet-level alpha columns (requires ``_tick_px`` in ``frame``)."""
    return frame.with_columns([a.expr.alias(a.name) for a in ALPHAS if a.expr is not None])


def robust_z_fit(df: pl.DataFrame, columns: list[str]) -> dict[str, tuple[float, float]]:
    """Robust-z stats fitted on TRAIN only: (median, 1.4826 * MAD)."""
    stats = {}
    for c in columns:
        x = df[c].drop_nulls().to_numpy().astype("float64")
        if x.size == 0:
            stats[c] = (0.0, 1.0)
            continue
        med = float(np_median(x))
        mad = float(np_median(np_abs(x - med))) * 1.4826
        stats[c] = (med, mad if mad > 0 else 1.0)
    return stats


# numpy kept local so this module stays import-light (polars only at module level)
import numpy as np

np_median = np.median
np_abs = np.abs


def robust_z(x: np.ndarray, med: float, scale: float) -> np.ndarray:
    """(x - med) / scale clipped to +-5, null/inf -> 0."""
    out = (x.astype("float64") - med) / scale
    out = np.clip(out, -5.0, 5.0)
    out[~np.isfinite(out)] = 0.0
    return out
