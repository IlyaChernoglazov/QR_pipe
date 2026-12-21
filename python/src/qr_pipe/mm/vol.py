"""Volatility forecasting on the trade clock: EWMA and EGARCH, one
protocol.

Common target for every model: realized variance over the next n
aggressive orders, RV_n(i) = sum of squared per-trade log-mid returns
r_j^2 for j = i+1..i+n, at decision rows = last trade of each packet
inside tradable segments. All clocks are trade clocks. The horizon n is
per instrument: n_trades_map() picks N ~ (median trades/s x N_SEC
seconds) and grows it until the median share of zero-RV windows drops
below MAX_ZERO -- instruments trade at very different intensities, and
coarse-tick symbols need a longer trade clock to avoid flat targets.
N_TRADES stays the global default (and a uniform override via
QR_VOL_N_TRADES).

  - VERTOX ("Volatility forecasting from HFT"): EWMA and EGARCH(1,1) on
    per-trade returns, scaled to RV_n by a train-fitted constant c.
  - EGARCH-X machinery (exogenous shift term theta * x_t in the
    log-variance recursion) is kept generic for future drivers
    (e.g. trade intensity); the kernels accept an (n, k) exog matrix.

Sample: only universe-manifest symbol-days; the store's day file holds the
previous evening session, so session_mask keeps packets/events whose MSK
calendar date is D or prev(D) (the most recent partition before D where the
symbol has own-date trades -- weekend/holiday partitions are skipped).
Segments = tradable segments split at >GAP_SPLIT_S pauses, exactly as
clocks.py v7.

The per-day cache stores the trade frame only (one row per aggressive
order, with mid/r/flat120/tint columns); no other grids are kept.

Exogeneity / causality convention
---------------------------------
x_by_day passed to egarch_fit / egarch_forecast / egarch_forecast_n must
be aligned with r_by_day, and x[t] must be known BEFORE r[t] is
realized. The kernels then literally use x_t as the time-t conditioning
term:
    log h_t = omega + beta*log h_{t-1} + alpha*(|z_{t-1}|-E|z|)
              + gamma*z_{t-1} + theta*x_t.
For the n-trade-ahead forecast at decision row i the one-step term uses
x_{i+1} (= standardized state at the decision point); for steps k>=2 the
theta-term is FROZEN at theta*x_{i+1} -- x_t is a current-state shift
term held constant across the extrapolated horizon rather than assumed
to mean-revert. Rows with NaN x get a zero theta-term (pure EGARCH).
"""
from __future__ import annotations

import hashlib
import math
import json
import os
import time
import collections
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from numba import njit

from . import clocks, data
from .config import MMConfig
from .tape import TRADE

NS_PER_S = clocks.NS_PER_S
MSK_OFFSET_NS = clocks.MSK_OFFSET_NS
DAY_NS = clocks.DAY_NS

VOL_VERSION = "v12"  # v12: aggressor leg = larger order_id (fx side fix);
# v11: prev session day = previous partition with
# own-date trades of the symbol (weekend/holiday partitions skipped);
# v10: entropy channels removed (negative result)
N_TRADES = int(os.environ.get("QR_VOL_N_TRADES", "50"))  # horizon, trades
N_SEC = float(os.environ.get("QR_VOL_N_SEC", "120"))     # wall-clock horizon, s
MAX_ZERO = float(os.environ.get("QR_VOL_MAX_ZERO", "0.01"))  # max zero-RV share
TRAIL_W = int(os.environ.get("QR_VOL_TRAIL_W", "120"))  # trailing window, trades
EWMA_LAMBDAS = tuple(np.round(np.arange(0.80, 0.996, 0.005), 3))

# Compute budget: restarts/iterations/seeds for the fitted models.
# Full defaults are sized for the main PC; QR_VOL_QUICK=1 shrinks every
# knob to a mini-test setting for a weak PC, and each QR_VOL_* override
# wins individually.
_QUICK = os.environ.get("QR_VOL_QUICK", "0") in ("1", "true", "yes")


def _effort(name: str, full: int, quick: int) -> int:
    return int(os.environ.get(name, str(quick if _QUICK else full)))


EGARCH_STARTS = _effort("QR_VOL_EGARCH_STARTS", 8, 3)   # egarch_fit restarts
HAWKES_STARTS = _effort("QR_VOL_HAWKES_STARTS", 6, 2)   # hawkes MLE restarts
HMM_STARTS = _effort("QR_VOL_HMM_STARTS", 10, 3)        # fit_hmm restarts
CATB_ITERS = _effort("QR_VOL_CATB_ITERS", 2000, 300)    # CatBoost iterations
CATB_SEEDS = _effort("QR_VOL_CATB_SEEDS", 5, 1)         # CatBoost seeds
CATB_TRAIN_DAYS = _effort("QR_VOL_CATB_TRAIN_DAYS", 5, 2)  # rolling train days


# ------------------------------------------------------------------- sample

def _ord(day: str) -> int:
    return _date.fromisoformat(day).toordinal()


def session_mask(ts_ns: np.ndarray, day: str, prev_day: str | None) -> np.ndarray:
    """Keep timestamps whose MSK calendar date is ``day`` or ``prev_day``
    (the previous session partition). prev_day may be None -> only ``day``."""
    from . import sample
    return sample.msk_date_mask(ts_ns, sample.keep_dates(day, prev_day))


def prev_store_day(cfg: MMConfig, day: str,
                   symbol: str | None = None) -> str | None:
    """Previous session partition before ``day``.

    With ``symbol``: most recent partition where the symbol has own-date
    trades (sample.prev_session_day -- walks the full store, skipping
    weekend/holiday partitions). Without: largest partition strictly
    before ``day`` (legacy range-limited behavior)."""
    if symbol is not None:
        from . import sample
        return sample.prev_session_day(cfg, day, symbol)
    days = [d for d in data.trading_days(cfg) if d < day]
    return days[-1] if days else None


def packet_frame(cfg: MMConfig, day: str, symbol: str,
                 prev_day: str | None = None,
                 sessions: tuple | None = None) -> dict:
    """Session-filtered packet grid (clocks v7 semantics).

    Same arrays as clocks.event_frame plus ``seg`` built AFTER dropping
    non-session packets/events and splitting tradable segments at
    > GAP_SPLIT_S holes. ``sessions`` selects the clock window
    (default: sample.active_sessions(), i.e. the fx main session).
    """
    from . import sample
    if prev_day is None:
        prev_day = prev_store_day(cfg, day, symbol)
    sessions = tuple(sessions) if sessions else sample.active_sessions()

    tape = data.load_raw_tape(cfg, day, symbol)
    keep_ev = sample.session_mask(tape.ts, day, prev_day, sessions,
                                  cfg.calendar)
    keep_leg = clocks.dedupe_trade_legs(tape)
    ev_ts = tape.ts[keep_ev & keep_leg]
    ev_trade = np.cumsum(
        (tape.action[keep_ev & keep_leg] == TRADE)
        & (tape.trade_id[keep_ev & keep_leg] != -1))

    packets = data.load_packets(cfg, day, symbol, clocks.PACKET_COLS)
    pts = packets["ts_ns"].cast(pl.Int64).to_numpy()
    pm = sample.session_mask(pts, day, prev_day, sessions, cfg.calendar)
    packets = packets.filter(pl.Series(pm))
    pts = pts[pm]
    trad = packets["tradable"].to_numpy()
    phase = packets["phase"].to_numpy()
    bid = packets["bid_px"].to_numpy().astype("float64")
    ask = packets["ask_px"].to_numpy().astype("float64")
    tick_sc = cfg.tick_scaled(symbol)
    mid = (bid + ask) / 2.0 / tick_sc          # in ticks
    mid_px = (bid + ask) / 2.0 / 1e8           # in price units
    ok = clocks.packet_ok(packets)
    seg = data.seg_ids(trad, phase)
    dts = np.diff(pts)
    gap_split = (dts > int(clocks.GAP_SPLIT_S * NS_PER_S)) \
        & (np.diff(seg) == 0) & trad[1:]
    if gap_split.any():
        seg = np.cumsum(np.r_[True, (np.diff(seg) != 0) | gap_split])
    n_gap_splits = int(gap_split.sum())
    gap_s_removed = float(dts[gap_split].sum() / NS_PER_S)

    seg_start = np.flatnonzero(np.r_[True, np.diff(seg) != 0])
    seg_end = np.r_[seg_start[1:] - 1, len(seg) - 1] if len(seg_start) else seg_start
    dur = pts[seg_end] - pts[seg_start]
    tradable_s = float(dur[trad[seg_start]].sum() / NS_PER_S) if len(dur) else 0.0

    return {
        "ts": pts, "seg": seg, "valid": ok, "trad": trad,
        "bid": bid / tick_sc, "ask": ask / tick_sc,   # in ticks
        "mid": mid, "mid_px": mid_px,
        "tape": tape, "keep_ev": keep_ev,
        "tradable_s": tradable_s,
        "n_gap_splits": n_gap_splits, "gap_s_removed": gap_s_removed,
        "n_events_total": int(len(ev_ts)),
        "n_trades_total": int(ev_trade[-1]) if len(ev_trade) else 0,
        "n_dropped_session": int((~pm).sum()),
    }


def asof_in_seg(src_ts: np.ndarray, src_seg: np.ndarray, src_val: np.ndarray,
                q_ts: np.ndarray, q_seg: np.ndarray) -> np.ndarray:
    """Last src value with ts <= q inside the same segment (NaN if none)."""
    idx = np.searchsorted(src_ts, q_ts, "right") - 1
    hit = (idx >= 0) & (idx < len(src_seg)) & (src_seg[np.clip(idx, 0, None)] == q_seg)
    out = np.full(len(q_ts), np.nan)
    out[hit] = src_val[idx[hit]]
    return out


def asof_last(src_ts: np.ndarray, src_val: np.ndarray,
              q_ts: np.ndarray) -> np.ndarray:
    """Last src value with ts <= q_ts (NaN before the first source)."""
    idx = np.searchsorted(src_ts, q_ts, "right") - 1
    out = np.full(len(q_ts), np.nan)
    hit = idx >= 0
    out[hit] = src_val[idx[hit]]
    return out


def mkt_var_series(tr: pl.DataFrame, lam: float = 0.94,
                   init_var: float | None = None
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Market-volatility series of a reference instrument: EWMA variance
    state h_t at each of ITS trades (uses trades < t -- causal for any
    row stamped t). Returns (ts, h) ready for asof_last joins into
    another instrument's decision rows / trade sequence.

    ``init_var`` (optional): starting variance state. Pass the previous
    day's terminal variance (or the previous day's variance of ref
    returns) to make the series strictly causal end-to-end; the default
    h_0 = var(all r of the day) is a day-level constant, so the first
    ~1/(1-lam) seeds carry a microscopic look-ahead (rel ~1e-6)."""
    r = np.asarray(tr["r"], float)
    if init_var is None:
        init_var = float(np.nanvar(r[np.isfinite(r)])) \
            if np.isfinite(r).any() else 1.0
    h = ewma_forecast([r], lam, float(init_var))[0]
    return tr["ts"].to_numpy(), h


def open_profile(train_rows: list[pl.DataFrame], k: int = 50,
                 lo: float = 0.3, hi: float = 5.0) -> np.ndarray:
    """Multiplicative session-open boost profile, length k.

    For each train day take rv of decision row j (position in the day)
    over the day's median rv; profile[j] = median over days, clipped to
    [lo, hi] and relaxed to 1.0 at j = k-1 (the tail of the profile is
    the same-day baseline). Applied as h_j *= profile[j] for the first
    k rows of a test day: the deterministic 10:00 spike is a seasonal
    prior, not something a recursion can learn in time."""
    stats = []
    for rr in train_rows:
        rv = np.asarray(rr["rv"], float)
        med = np.nanmedian(rv[np.isfinite(rv) & (rv > 0)])
        if np.isfinite(med) and med > 0:
            stats.append(rv[:k] / med)
    prof = np.ones(k)
    if stats:
        S = np.vstack([np.pad(s, (0, k - len(s)),
                              constant_values=np.nan) for s in stats])
        med = np.nanmedian(S, axis=0)
        prof[:len(med)] = np.where(np.isfinite(med), med, 1.0)
    prof = np.clip(prof, lo, hi)
    prof[-1] = 1.0
    return prof


def trades_frame(fr: dict) -> pl.DataFrame:
    """One row per aggressive order = one trade.

    Raw tape: each trade_id has exactly 2 legs; the aggressor leg is the
    one with the larger (newer) order_id -- row order is NOT aggressor-
    first on MOEX fx (buy leg always written first), and on both markets
    the order-id rule agrees 100% with the add-time rule. The aggressor
    carries its order_id across all its fills. A trade groups the
    aggressor legs by order_id (never spans packets):
    volume = sum of fill volumes, side = aggressor side, ts/seg/pkt of the
    packet. Trades in non-tradable segments are dropped. mid = last valid
    packet mid <= ts in the same segment; r = log-mid return in bp vs the
    previous trade (NaN across segment boundaries).
    """
    tape, kev = fr["tape"], fr["keep_ev"]
    pts, seg, trad = fr["ts"], fr["seg"], fr["trad"]
    sel = (tape.action == TRADE) & (tape.trade_id != -1) & kev
    idx = np.flatnonzero(sel)
    if len(idx) == 0:
        return pl.DataFrame(schema={
            "ts": pl.Int64, "seg": pl.Int64, "pkt": pl.Int64,
            "vol": pl.Float64, "side": pl.Int8, "mid": pl.Float64,
            "r": pl.Float64})
    tid = tape.trade_id[idx]
    o = np.lexsort((tape.order_id[idx], tid))   # by tid, then order_id
    last = np.r_[tid[o][1:] != tid[o][:-1], True]
    first = np.sort(idx[o[last]])             # aggressor legs, seq order
    oid = tape.order_id[first]
    _, inv = np.unique(oid, return_inverse=True)
    rep = np.full(inv.max() + 1, len(first))  # first-leg index per order_id
    np.minimum.at(rep, inv, np.arange(len(first)))
    g_vol = np.zeros(len(rep)); np.add.at(g_vol, inv, tape.volume[first])
    order = np.argsort(rep)                    # trades in first-fill order
    t_ts = tape.ts[first[rep[order]]]
    t_vol = g_vol[order].astype(np.float64)
    t_side = tape.side[first[rep[order]]]
    pkt = np.searchsorted(pts, t_ts, "left")
    keep = pkt < len(pts)
    keep[keep] &= trad[pkt[keep]]
    t_ts, t_vol, t_side, pkt = t_ts[keep], t_vol[keep], t_side[keep], pkt[keep]
    t_seg = seg[pkt] if len(pkt) else np.empty(0, np.int64)
    mid = asof_in_seg(pts[fr["valid"]], seg[fr["valid"]],
                      fr["mid_px"][fr["valid"]], t_ts, t_seg)
    r = np.full(len(t_ts), np.nan)
    if len(t_ts) > 1:
        same = np.diff(t_seg, prepend=t_seg[0] - 1) == 0
        ok = np.isfinite(mid[1:]) & np.isfinite(mid[:-1]) & same[1:]
        r[1:][ok] = 1e4 * np.diff(np.log(np.where(mid > 0, mid, np.nan)))[ok]
    return pl.DataFrame({
        "ts": t_ts, "seg": t_seg.astype(np.int64), "pkt": pkt.astype(np.int64),
        "vol": t_vol, "side": t_side.astype(np.int8), "mid": mid, "r": r})


def flat_share(r: np.ndarray, seg: np.ndarray, w: int = TRAIL_W) -> np.ndarray:
    """Share of sign-0 returns in the trailing ``w`` trades (per segment)."""
    flat = (r == 0).astype(float)
    out = np.full(len(r), np.nan)
    bnd = np.flatnonzero(np.r_[True, np.diff(seg) != 0])
    bnd = np.r_[bnd, len(r)]
    for a, b in zip(bnd[:-1], bnd[1:]):
        if b - a < 2:
            continue
        out[a:b] = (pd.Series(flat[a:b])
                    .rolling(w, min_periods=1).mean().to_numpy())
    return out


def trade_intensity(tr_ts: np.ndarray, tr_seg: np.ndarray,
                    w: int = TRAIL_W) -> np.ndarray:
    """Trades per second over the trailing ``w`` trades within a segment.

    tint_t = (m-1) / ((ts_t - ts_{t-m+1}) / 1e9) where m = number of
    in-segment trades in the window ending at t (<= w). NaN for the
    first trade of a segment and for zero-duration windows."""
    out = np.full(len(tr_ts), np.nan)
    bnd = np.flatnonzero(np.r_[True, np.diff(tr_seg) != 0])
    bnd = np.r_[bnd, len(tr_ts)]
    for a, b in zip(bnd[:-1], bnd[1:]):
        n = b - a
        if n < 2:
            continue
        off = np.arange(n)
        j = np.maximum(off - w + 1, 0)         # window start offset
        dur = (tr_ts[a:b] - tr_ts[a + j]) / NS_PER_S
        with np.errstate(divide="ignore", invalid="ignore"):
            out[a:b] = np.where(dur > 0, (off - j) / dur, np.nan)
    return out


def build_day(cfg: MMConfig, day: str, symbol: str,
              prev_day: str | None = None,
              sessions: tuple | None = None):
    """Build the cached (trades, meta) pair for one symbol-day.

    trades = per-aggressive-order clock with mid/r plus the per-trade
    features flat120 (share of flat returns) and tint (trailing trade
    intensity) used by the EGARCH-X models.
    """
    fr = packet_frame(cfg, day, symbol, prev_day, sessions)

    tr = trades_frame(fr)
    if tr.height:
        fs = flat_share(tr["r"].to_numpy(), tr["seg"].to_numpy())
        ti = trade_intensity(tr["ts"].to_numpy(), tr["seg"].to_numpy())
        tr = tr.with_columns(pl.Series("flat120", fs),
                             pl.Series("tint", ti))

    tr = tr.with_columns(
        pl.lit(day).alias("date"), pl.lit(symbol).alias("symbol"))
    meta = {"date": day, "symbol": symbol,
            "n_gap_splits": fr["n_gap_splits"],
            "gap_s_removed": fr["gap_s_removed"],
            "n_dropped_session": fr["n_dropped_session"],
            "tradable_s": fr["tradable_s"],
            "n_packets": int(len(fr["ts"])),
            "n_events": fr["n_events_total"], "n_trades": tr.height,
            "n_tr_events": fr["n_trades_total"]}
    return tr, meta


# ------------------------------------------------------------------- cache

def vol_params(trail_w: int = TRAIL_W, n_trades: int = N_TRADES,
               sessions: tuple | None = None) -> str:
    from . import sample
    sess = sorted(sessions) if sessions else sorted(sample.active_sessions())
    payload = {"vol": VOL_VERSION, "grid": clocks.GRID_VERSION,
               "gap_s": clocks.GAP_SPLIT_S, "trail_w": trail_w,
               "n_trades": n_trades, "sessions": sess}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def vol_dir(cfg: MMConfig, phash: str | None = None) -> Path:
    return cfg.cache / "vol" / (phash or vol_params())


def _write_day_cache(cfg: MMConfig, phash: str | None, day: str,
                     symbol: str, tr, meta: dict) -> None:
    d = vol_dir(cfg, phash)
    d.mkdir(parents=True, exist_ok=True)
    tr.write_parquet(d / f"{symbol}_{day}_trades.parquet")
    (d / f"{symbol}_{day}_meta.json").write_text(json.dumps(meta))


def day_frames(cfg: MMConfig, day: str, symbol: str,
               prev_day: str | None = None, phash: str | None = None,
               verbose: bool = True,
               sessions: tuple | None = None):
    """Cached build of (trades, meta) for one symbol-day."""
    if phash is None:
        phash = vol_params(sessions=sessions)
    d = vol_dir(cfg, phash)
    pt = d / f"{symbol}_{day}_trades.parquet"
    pj = d / f"{symbol}_{day}_meta.json"
    if pt.exists():
        meta = json.loads(pj.read_text()) if pj.exists() else {}
        return pl.read_parquet(pt), meta
    t0 = time.time()
    tr, meta = build_day(cfg, day, symbol, prev_day, sessions)
    _write_day_cache(cfg, phash, day, symbol, tr, meta)
    if verbose:
        print(f"[vol] {symbol} {day}: {meta['n_events']} events, "
              f"{meta['n_packets']} packets, {meta['n_trades']} trades "
              f"in {time.time()-t0:.1f}s")
    return tr, meta


# ------------------------------------------------------------------ targets

@njit(cache=True)
def _ewma_seq(x, sg, lam):
    """Causal EWMA of ``x`` over the trade clock, restarted at each
    segment boundary. The first finite value of a segment initializes
    the state; NaN inputs are skipped (state carried)."""
    m_ = x.shape[0]
    out = np.full(m_, np.nan)
    e = 0.0
    have = False
    prev = np.int64(-1)
    for j_ in range(m_):
        if sg[j_] != prev:
            have = False
            prev = sg[j_]
        v = x[j_]
        if np.isfinite(v):
            if not have:
                e = v
                have = True
            else:
                e = lam * e + (1.0 - lam) * v
        if have:
            out[j_] = e
    return out


def feature_rows(tr: pl.DataFrame, n: int = N_TRADES) -> pl.DataFrame:
    """Decision rows on the trade clock: one row per LAST trade of each
    packet. Target RV_n(i) = sum r_j^2 over trades i+1..i+n inside the
    segment (row dropped if the window crosses a segment or hits NaN r);
    r_h = signed sum over the same window; dur_s = ts_{i+n} - ts_i.
    Features at i (ts <= ts_i): flat120, tint, ret_trail = log mid over
    the last n trades, mid_t, hour_msk.
    """
    schema = {"t": pl.Int64, "seg": pl.Int64, "i": pl.Int64,
              "rv": pl.Float64, "r_h": pl.Float64, "dur_s": pl.Float64,
              "ret_trail": pl.Float64, "mid_t": pl.Float64,
              "hour_msk": pl.Int64, "min_since_open": pl.Float64,
              "flat120": pl.Float64, "tint": pl.Float64}
    if tr is None or tr.height == 0:
        return pl.DataFrame(schema=schema)
    ts = tr["ts"].to_numpy(); sg = tr["seg"].to_numpy()
    pkt = tr["pkt"].to_numpy(); mid = tr["mid"].to_numpy()
    r = tr["r"].to_numpy()
    m = len(ts)
    is_dec = np.r_[pkt[1:] != pkt[:-1], True]      # last trade per packet
    dec = np.flatnonzero(is_dec)
    i2 = dec + n
    cs_r2 = np.r_[0.0, np.cumsum(np.where(np.isfinite(r), r, 0.0) ** 2)]
    cs_r = np.r_[0.0, np.cumsum(np.where(np.isfinite(r), r, 0.0))]
    cs_nan = np.r_[0, np.cumsum(~np.isfinite(r))]
    ok = i2 < m
    same = np.zeros(len(dec), bool); same[ok] = sg[i2[ok]] == sg[dec[ok]]
    i2c = np.clip(i2 + 1, 0, m)
    n_nan = cs_nan[i2c] - cs_nan[dec + 1]
    keep = ok & same & (n_nan == 0)
    dec, i2 = dec[keep], i2[keep]
    if len(dec) == 0:
        return pl.DataFrame(schema=schema)
    rv = cs_r2[i2 + 1] - cs_r2[dec + 1]
    rh = cs_r[i2 + 1] - cs_r[dec + 1]
    dur = (ts[i2] - ts[dec]) / NS_PER_S
    mid_t = mid[dec]
    ip = dec - n
    has_p = (ip >= 0) & (sg[np.clip(ip, 0, None)] == sg[dec])
    mid_p = np.where(has_p, mid[np.clip(ip, 0, None)], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret_trail = np.where((mid_t > 0) & (mid_p > 0),
                             1e4 * np.log(mid_t / mid_p), np.nan)
    seg_start = {}
    for s in np.unique(sg):
        seg_start[s] = ts[sg == s][0]
    mso = np.array([(ts[dec[j]] - seg_start[sg[dec[j]]]) / 60e9
                    for j in range(len(dec))])
    out = pl.DataFrame({
        "t": ts[dec], "seg": sg[dec], "i": dec.astype(np.int64),
        "rv": rv, "r_h": rh, "dur_s": dur,
        "ret_trail": ret_trail, "mid_t": mid_t,
        "hour_msk": ((ts[dec] + MSK_OFFSET_NS) // (3600 * NS_PER_S)) % 24,
        "min_since_open": mso})
    if "flat120" in tr.columns:
        out = out.with_columns(
            pl.Series("flat120", tr["flat120"].to_numpy()[dec]))
    if "tint" in tr.columns:
        out = out.with_columns(
            pl.Series("tint", tr["tint"].to_numpy()[dec]))
    return out


PK_FEAT_COLS = ["ts_ns", "spread", "imb_l1", "imb_l5", "depth_bid_l5",
                "depth_ask_l5", "ofi_sum_10s", "signed_volume_10s",
                "trade_count_10s", "realized_var_10s", "volume",
                "buy_aggr_volume", "sell_aggr_volume"]

CB_FEATURES = ["flat120", "tint", "ret_trail", "hour_msk",
               "min_since_open", "mkt_logvar",
               "logrv_50", "logrv_100", "logrv_200", "dur_back_s",
               "vol_trail", "buy_share", "spread", "imb_l1", "imb_l5",
               "log_depth_l5", "ofi_sum_10s", "signed_volume_10s",
               "trade_count_10s", "rv_10s", "aggr_buy_share",
               "min_day_msk", "trades_since_open",
               "in_fix_win", "in_cbr_win", "evt_in_hrz",
               "min_to_1000", "min_to_1530", "min_to_1700",
               "min_to_1800", "min_after_1530", "min_after_1800",
               "upd_rate_10s",
               "em_side_f", "em_side_s", "em_svol_f", "em_svol_s",
               "em_vol_f", "em_vol_s", "em_dt_f", "em_dt_s",
               "em_tox_f", "em_tox_s",
               "em_imb1_f", "em_imb1_s", "em_imb5_f", "em_imb5_s",
               "em_aimb5_f", "em_aimb5_s", "em_sprd_f", "em_sprd_s",
               "em_ldep_f", "em_ldep_s", "em_ofi_f", "em_ofi_s",
               "em_tcnt_f", "em_tcnt_s"]


def cb_features(cfg: MMConfig, day: str, symbol: str,
                n: int = N_TRADES,
                prev_day: str | None = None,
                sessions: tuple | None = None) -> pl.DataFrame:
    """Loader wrapper around cb_features_frame: pulls the day's trade
    frame and packet state from the cache/store and builds the
    decision-row feature matrix."""
    tr, _ = day_frames(cfg, day, symbol, prev_day=prev_day,
                       sessions=sessions)
    pk = data.load_packets(cfg, day, symbol, PK_FEAT_COLS)
    return cb_features_frame(tr, pk, n)


def cb_features_frame(tr: pl.DataFrame, pk: pl.DataFrame | None,
                      n: int = N_TRADES) -> pl.DataFrame:
    """Phase-2b decision-row feature matrix for nonlinear forecasters.

    Pure function of the trade frame ``tr`` (build_day output) and the
    packet-state frame ``pk`` (PK_FEAT_COLS columns, may be None/empty) --
    no store access, safe for truncation checks.

    Rows = feature_rows() decision rows (target ``rv``, plus ``r_h``,
    ``dur_s``, ``mid_t``). All features are causal (ts <= ts_i):

      flat120, tint, ret_trail, hour_msk   -- from feature_rows
      logrv_{n,2n,4n}  -- log1p trailing RV over last w trades, same-seg
      dur_back_s       -- seconds covered by the last n trades
      vol_trail        -- mean taker volume over last n trades
      buy_share        -- aggressor buy share over last n trades
      spread, imb_l1, imb_l5, log_depth_l5, ofi_sum_10s,
      signed_volume_10s, trade_count_10s, rv_10s, aggr_buy_share
                         -- packet state, asof last packet with ts <= t_i
      min_day_msk      -- continuous minute of day (MSK)
      in_fix_win       -- inside 10:00-15:30 MSK (spot algo window)
      in_cbr_win       -- inside 17:00-18:00 MSK (CBR fixing risk)
      min_to_{1000,1530,1700,1800} -- signed minutes to session events
      min_after_{1530,1800}        -- minutes PAST the event boundary
                                      (0 before it) -- post-fixing decay
      evt_in_hrz       -- 17:00 estimated inside the n-trade horizon
                         (min_to_1700*60 <= dur_back_s)
      trades_since_open -- trades since segment start (EWMA staleness)
      upd_rate_10s     -- packet updates per second, trailing 10s
      em_{sig}_{f,s}   -- EWMA on the trade clock, hl = 64 / 512 trades:
                         side (sign imbalance), svol (signed volume),
                         vol, dt (inter-trade sec), imb1/imb5/aimb5
                         (book imbalance + |.|), sprd, ldep, ofi, tcnt
      em_tox_{f,s}     -- |EWMA signed vol| / EWMA vol (VPIN proxy)
    """
    rows = feature_rows(tr, n)
    if rows.height == 0:
        return rows
    ts = tr["ts"].to_numpy(); sg = tr["seg"].to_numpy()
    r = tr["r"].to_numpy(); vol = tr["vol"].to_numpy()
    side = tr["side"].to_numpy()
    i = rows["i"].to_numpy(); seg_i = rows["seg"].to_numpy()

    cs_r2 = np.r_[0.0, np.cumsum(np.where(np.isfinite(r), r, 0.0) ** 2)]
    cs_vol = np.r_[0.0, np.cumsum(np.nan_to_num(vol))]
    cs_buy = np.r_[0.0, np.cumsum((side > 0).astype(float))]

    def trail(cs, w):
        j = i - w + 1
        ok = (j >= 0) & (sg[np.clip(j, 0, None)] == seg_i)
        v = cs[i + 1] - cs[np.clip(j, 0, None)]
        return np.where(ok, v, np.nan)

    feats = {}
    for w in (n, 2 * n, 4 * n):
        feats[f"logrv_{w}"] = np.log1p(trail(cs_r2, w))
    j = i - n + 1
    feats["dur_back_s"] = np.where(
        (j >= 0) & (sg[np.clip(j, 0, None)] == seg_i),
        (ts[i] - ts[np.clip(j, 0, None)]) / NS_PER_S, np.nan)
    feats["vol_trail"] = trail(cs_vol, n) / n
    feats["buy_share"] = trail(cs_buy, n) / n

    if pk is not None and pk.height:
        pts = pk["ts_ns"].cast(pl.Int64).to_numpy()
        j = np.clip(np.searchsorted(pts, rows["t"].to_numpy(),
                                    "right") - 1, 0, None)
        spread = pk["spread"].to_numpy().astype(float)[j]
        depth = (pk["depth_bid_l5"].to_numpy().astype(float)[j]
                 + pk["depth_ask_l5"].to_numpy().astype(float)[j])
        bag = pk["buy_aggr_volume"].to_numpy().astype(float)[j]
        sag = pk["sell_aggr_volume"].to_numpy().astype(float)[j]
        feats["spread"] = spread
        feats["imb_l1"] = pk["imb_l1"].to_numpy().astype(float)[j]
        feats["imb_l5"] = pk["imb_l5"].to_numpy().astype(float)[j]
        feats["log_depth_l5"] = np.log1p(depth)
        feats["ofi_sum_10s"] = pk["ofi_sum_10s"].to_numpy().astype(float)[j]
        feats["signed_volume_10s"] = \
            pk["signed_volume_10s"].to_numpy().astype(float)[j]
        feats["trade_count_10s"] = \
            pk["trade_count_10s"].to_numpy().astype(float)[j]
        feats["rv_10s"] = pk["realized_var_10s"].to_numpy().astype(float)[j]
        feats["aggr_buy_share"] = np.where(bag + sag > 0,
                                           bag / (bag + sag), np.nan)

    # ---- calendar / event clock (known in advance -> causal)
    msk_ns = rows["t"].to_numpy() + MSK_OFFSET_NS
    min_day = (msk_ns % DAY_NS) / (60.0 * NS_PER_S)
    feats["min_day_msk"] = min_day
    feats["in_fix_win"] = ((min_day >= 600.0)
                           & (min_day < 930.0)).astype(np.float64)
    feats["in_cbr_win"] = ((min_day >= 1020.0)
                           & (min_day < 1080.0)).astype(np.float64)
    feats["min_to_1000"] = 600.0 - min_day
    feats["min_to_1530"] = 930.0 - min_day
    feats["min_to_1700"] = 1020.0 - min_day
    feats["min_to_1800"] = 1080.0 - min_day
    feats["min_after_1530"] = np.clip(min_day - 930.0, 0.0, None)
    feats["min_after_1800"] = np.clip(min_day - 1080.0, 0.0, None)
    first_i = np.zeros(int(sg.max()) + 1, np.int64)
    for s_ in np.unique(sg):
        first_i[s_] = np.searchsorted(sg, s_)
    feats["trades_since_open"] = (i - first_i[seg_i]).astype(np.float64)
    feats["evt_in_hrz"] = (
        (feats["min_to_1700"] >= 0)
        & (feats["min_to_1700"] * 60.0
           <= np.nan_to_num(feats["dur_back_s"], nan=0.0))
    ).astype(np.float64)

    # ---- flow EWMAs on the trade clock (half-lives 64 / 512 trades)
    side_f = side.astype(np.float64)
    vol_f = np.nan_to_num(vol, nan=0.0)
    dts = np.full(len(ts), np.nan)
    dts[1:] = (ts[1:] - ts[:-1]) / NS_PER_S
    dts[1:][sg[1:] != sg[:-1]] = np.nan
    sig = {"side": side_f, "svol": side_f * vol_f, "vol": vol_f,
           "dt": np.clip(dts, 0.0, 600.0)}
    if pk is not None and pk.height:
        jt = np.searchsorted(pts, ts, "right") - 1
        ok_t = jt >= 0
        jc = np.clip(jt, 0, None)

        def _asof(col):
            return np.where(ok_t, pk[col].to_numpy().astype(float)[jc],
                            np.nan)

        sig["imb1"] = _asof("imb_l1")
        sig["imb5"] = _asof("imb_l5")
        sig["aimb5"] = np.abs(sig["imb5"])
        sig["sprd"] = _asof("spread")
        dep = (_asof("depth_bid_l5") + _asof("depth_ask_l5"))
        sig["ldep"] = np.where(ok_t, np.log1p(np.nan_to_num(dep)),
                               np.nan)
        sig["ofi"] = _asof("ofi_sum_10s")
        sig["tcnt"] = _asof("trade_count_10s")
        j2 = np.searchsorted(pts, rows["t"].to_numpy(), "right")
        j1 = np.searchsorted(
            pts, rows["t"].to_numpy() - 10 * NS_PER_S, "left")
        feats["upd_rate_10s"] = (j2 - j1) / 10.0
    for sfx, hl in (("f", 64.0), ("s", 512.0)):
        lam_ = 0.5 ** (1.0 / hl)
        em = {k_: _ewma_seq(x, sg, lam_) for k_, x in sig.items()}
        for k_, v in em.items():
            feats[f"em_{k_}_{sfx}"] = v[i]
        feats[f"em_tox_{sfx}"] = (
            np.abs(em["svol"][i])
            / np.clip(em["vol"][i], 1e-12, None))
    return rows.hstack(pl.DataFrame(feats))


def cb_feature_cols(n: int = N_TRADES) -> list[str]:
    """CB_FEATURES with the logrv_{n,2n,4n} trailing-RV names matching
    horizon ``n`` (CB_FEATURES itself stays the n=N_TRADES default)."""
    sub = {"logrv_50": f"logrv_{n}", "logrv_100": f"logrv_{2 * n}",
           "logrv_200": f"logrv_{4 * n}"}
    return [sub.get(c, c) for c in CB_FEATURES]


# ------------------------------------------------------- per-inst horizon

_N_GROW = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
_N_SAMPLE_DAYS = 15


def _sample_recs(recs):
    """Normalize kept-sample recs -> [{inst, market, symbol, date, prev}].

    Accepts objects with ``.items()`` (sample.Sample -- its 5-tuples
    (inst, market, symbol, date, prev)), polars DataFrames (e.g.
    SMP.kept() rows; non-kept rows are skipped), dicts keyed
    inst/symbol/date + prev_day|prev_date (+ optional market), or plain
    (inst, market, symbol, date, prev) / (inst, symbol, date, prev)
    tuples."""
    if isinstance(recs, pl.DataFrame):
        recs = recs.iter_rows(named=True)
    elif hasattr(recs, "items") and not isinstance(recs, dict):
        recs = recs.items()
    out = []
    for r in recs:
        if isinstance(r, dict):
            if r.get("keep") is False:
                continue
            out.append({"inst": str(r["inst"]),
                        "market": r.get("market"),
                        "symbol": r["symbol"], "date": r["date"],
                        "prev": r.get("prev_day") or r.get("prev_date")})
            continue
        t = tuple(r)
        if len(t) == 5:
            inst, market, sym, d, prev = t
        elif len(t) == 4:
            inst, sym, d, prev = t
            market = None
        else:
            raise ValueError(f"cannot parse sample rec {r!r}")
        out.append({"inst": str(inst), "market": market,
                    "symbol": sym, "date": d, "prev": prev})
    return out


def _vol_cfg(cfg, market):
    """Resolve the per-market MMConfig: ``cfg`` may be a plain MMConfig
    (single-market runs), a {market: cfg} dict, a callable
    market -> cfg, or a sample.Sample (its .cfg(market))."""
    if isinstance(cfg, MMConfig):
        return cfg
    if isinstance(cfg, dict):
        return cfg[market]
    if hasattr(cfg, "cfg"):
        return cfg.cfg(market)
    if callable(cfg):
        return cfg(market)
    return cfg


def n_trades_map(cfg, recs, insts=None, target_s=None, max_zero=None,
                 verbose=True) -> dict:
    """Per-instrument forward horizon in trades.

    Instruments trade at very different intensities (TOM ~2/s, TOD
    ~0.4/s), so a single N_TRADES means wildly different wall-clock
    horizons and, on coarse-tick symbols (CR), a fat share of zero-RV
    windows. For each instrument this picks

        N0 = max(5, round(median trades/s x target_s))

    estimated over <=15 evenly spaced kept days, then grows N by the
    factors _N_GROW until the median share of zero-RV feature_rows
    windows over the sampled days is <= max_zero (days too short to
    form a window are skipped; if no factor qualifies the largest N is
    kept and flagged in the printout).

    ``recs`` = kept sample recs in any shape _sample_recs accepts
    (e.g. ``SMP.items()`` or ``SMP.kept()``); ``cfg`` = anything
    _vol_cfg accepts (e.g. the Sample itself or {market: cfg}).
    If QR_VOL_N_TRADES is set in the env, returns the legacy uniform
    {inst: int(env)} map instead."""
    target_s = N_SEC if target_s is None else float(target_s)
    max_zero = MAX_ZERO if max_zero is None else float(max_zero)
    rec_list = _sample_recs(recs)
    if insts is None:
        insts = sorted({r["inst"] for r in rec_list})
    insts = [str(getattr(i, "key", i)) for i in insts]
    env_n = os.environ.get("QR_VOL_N_TRADES")
    if env_n:
        out = {i: int(env_n) for i in insts}
        if verbose:
            print(f"[vol] QR_VOL_N_TRADES={env_n} -> uniform N {out}")
        return out
    rows, out = [], {}
    for inst in insts:
        rs = sorted((r for r in rec_list if r["inst"] == inst),
                    key=lambda r: r["date"])
        if len(rs) > _N_SAMPLE_DAYS:
            idx = sorted(set(np.linspace(0, len(rs) - 1, _N_SAMPLE_DAYS)
                             .round().astype(int)))
            rs = [rs[j] for j in idx]
        frames, syms = [], []
        for r in rs:
            c = _vol_cfg(cfg, r["market"])
            tr, _ = day_frames(c, r["date"], r["symbol"],
                               prev_day=r["prev"], verbose=False)
            frames.append(tr)
            syms.append(str(r["symbol"]))
        lams = []
        for tr in frames:
            if tr is None or tr.height < 2:
                continue
            ts = tr["ts"].to_numpy()
            dur = (ts[-1] - ts[0]) / NS_PER_S
            if dur > 0:
                lams.append((tr.height - 1) / dur)
        lam = float(np.median(lams)) if lams else np.nan
        n0 = max(5, int(round(lam * target_s))) if np.isfinite(lam) \
            else max(5, N_TRADES)
        n_fin, z_fin, dur_fin = n0, np.nan, np.nan
        hit_ladder_end = all(tr is None or tr.height == 0
                             for tr in frames)
        if not hit_ladder_end:
            for f in _N_GROW:
                n = max(5, int(round(n0 * f)))
                zs, ds = [], []
                for tr in frames:
                    if tr is None or tr.height == 0:
                        continue
                    fr = feature_rows(tr, n)
                    if fr.height == 0:
                        continue
                    zs.append(float((fr["rv"].to_numpy() == 0).mean()))
                    ds.append(float(np.median(fr["dur_s"].to_numpy())))
                z = float(np.median(zs)) if zs else np.nan
                n_fin = n
                if np.isfinite(z):
                    z_fin = z
                if ds:
                    dur_fin = float(np.median(ds))
                if np.isfinite(z) and z <= max_zero:
                    break
            else:
                hit_ladder_end = True
        out[inst] = n_fin
        rows.append({"inst": inst,
                     "symbol": ",".join(sorted(set(syms))) or "-",
                     "lam_per_s": lam, "N": n_fin,
                     "med_dur_s": dur_fin, "zero_share": z_fin,
                     "_warn": hit_ladder_end})
    if verbose and rows:
        tbl = pl.DataFrame(rows)
        print(tbl.select("inst", "symbol",
                         pl.col("lam_per_s").round(3), "N",
                         pl.col("med_dur_s").round(1),
                         pl.col("zero_share").round(4)))
        bad = tbl.filter(pl.col("_warn"))["inst"].to_list()
        if bad:
            print(f"[vol] WARNING {bad}: kept the largest N -- zero-RV "
                  f"share still > {max_zero} or no usable days")
    return out


# ------------------------------------------------------------------- models

class QlikeLoss:
    """CatBoost custom objective: stabilized QLIKE on log-RV targets.

    Target t = log y (y = realized var > 0). Approx a ~= log h.
    L(a, t) = e^{t-a} + a;  dL/da = 1 - e^{t-a};  d2L/da2 = e^{t-a}.
    Stabilization (QLIKE Hessian -> 0 when e^{t-a} -> 0 makes Newton steps
    -der1/der2 diverge): exponent clipped to [-20, 10], Hessian floored
    at 0.1 -> per-leaf step bounded ~ +-10. Still exact up to the clips.
    Must stay numba-compatible — CatBoost njit-compiles this method.
    File-based because CatBoost inspects the class source to JIT it.
    """

    def calc_ders_range(self, approxes, targets, weights):
        result = []
        for j in range(len(targets)):
            u = targets[j] - approxes[j]
            if u > 10.0:
                u = 10.0
            elif u < -20.0:
                u = -20.0
            e = math.exp(u)
            if e < 0.1:
                e = 0.1
            result.append((1.0 - e, e))
        return result


def qlike_star(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    """QLIKE* = y/h + log h (defined at y=0; pairwise diffs = QLIKE diffs)."""
    return y / h + np.log(h)


def clip_fc(fc: np.ndarray, ref: np.ndarray,
            lo: float = 0.005, hi: float = 0.995) -> np.ndarray:
    """Clip forecasts to the [lo, hi] quantile range of a positive
    reference (calibrated train predictions and/or realized targets).

    A diverged recursion (or a numerically exploded fold) can emit
    h ~ e^50; a single such value poisons mean losses, the DM test and
    the multiplicative calibration c = mean(y)/mean(h). Clipping to the
    range the model itself produced on train rows (unioned with the
    target range, so realized extremes stay reachable) keeps the
    ranking of sane rows and bounds the damage to a capped value."""
    r = np.asarray(ref, float)
    r = r[np.isfinite(r) & (r > 0)]
    out = np.asarray(fc, float)
    if not len(r):
        return out
    a, b = np.quantile(r, [lo, hi])
    return np.clip(out, a, b)


def bh_qvalues(t_stats) -> np.ndarray:
    """Benjamini-Hochberg q-values for a family of DM t-stats
    (two-sided, normal approximation): the smallest level at which each
    test would still be rejected after the multiplicity correction."""
    from scipy.stats import norm
    t = np.asarray(t_stats, float)
    q = np.full(len(t), np.nan)
    m = np.isfinite(t)
    k = int(m.sum())
    if not k:
        return q
    p = 2 * norm.sf(np.abs(t[m]))
    order = np.argsort(p)
    adj = p[order] * k / np.arange(1, k + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    qv = np.empty(k)
    qv[order] = np.minimum(adj, 1.0)
    q[np.flatnonzero(m)] = qv
    return q


def qlike(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Standard Patton QLIKE on y>0 rows only."""
    m = y > 0
    out = np.full(len(y), np.nan)
    out[m] = y[m] / h[m] - np.log(y[m] / h[m]) - 1.0
    return out


def folds(days: list[str], train: int = 10, test: int = 5,
          step: int = 5) -> list[dict]:
    """Walk-forward folds: [train days][test days], non-overlapping tests."""
    days = sorted(days)
    out = []
    i = 0
    while i + train + test <= len(days):
        out.append({"train": days[i:i + train],
                    "test": days[i + train:i + train + test]})
        i += step
    return out


@njit(cache=True)
def _ewma_path(r, lam, h0):
    """EWMA variance recursion on one return array.

    h[t] = state BEFORE observing r[t]; NaN r leaves the state
    unchanged. Returns (h, h_last) with h_last = state after the last
    finite r (overnight carry / warming also uses this: run it on the
    warm array and keep only h_last)."""
    h = np.empty(len(r))
    hp = h0
    for t in range(len(r)):
        h[t] = hp
        rt = r[t]
        if np.isfinite(rt):
            hp = lam * hp + (1 - lam) * rt ** 2
    return h, hp


def ewma_forecast(r_by_day: list[np.ndarray], lam: float,
                  init_var: float,
                  warm_r: list[np.ndarray] | None = None
                  ) -> list[np.ndarray]:
    """One-step EWMA variance forecasts per bar; reset to init each day.

    h_t = lam*h_{t-1} + (1-lam)*r_{t-1}^2, h_0 = init_var. Returns forecast
    for bar t (uses bars < t); NaN r values propagate h unchanged.
    warm_r (optional): per-day arrays of returns that precede the day --
    the recursion then starts from the previous day's terminal variance
    instead of init_var (overnight state carry-over)."""
    out = []
    for d, r in enumerate(r_by_day):
        hp = float(init_var)
        if warm_r is not None and warm_r[d] is not None:
            _, hp = _ewma_path(np.asarray(warm_r[d], float), lam, hp)
        h, _ = _ewma_path(np.asarray(r, float), lam, hp)
        out.append(h)
    return out


def _flat_days(r_by_day):
    """Concatenate day arrays with per-day lengths for the njit kernels."""
    lens = np.array([len(r) for r in r_by_day], np.int64)
    r = np.concatenate([np.asarray(x, float) for x in r_by_day]) \
        if len(lens) else np.empty(0)
    return r, lens


def _flat_x(x_by_day, lens) -> np.ndarray:
    """Flatten optional exog days into an (n, k) matrix; (n, 0) when None.
    Accepts per-day 1-D arrays (one channel) or (n_d, k) matrices."""
    n = int(lens.sum())
    if x_by_day is None or not len(x_by_day):
        return np.zeros((n, 0))
    if np.asarray(x_by_day[0]).ndim == 1:
        return np.concatenate(
            [np.asarray(v, float) for v in x_by_day]).reshape(n, 1)
    return np.concatenate([np.asarray(v, float) for v in x_by_day], axis=0)


def _theta_vec(params: dict, k: int) -> np.ndarray:
    """theta as a length-k vector (zeros when absent)."""
    t = params.get("theta")
    th = np.zeros(k)
    if t is not None:
        tv = np.atleast_1d(np.asarray(t, float))
        m = min(k, len(tv))
        th[:m] = tv[:m]
    return th


@njit(cache=True)
def _egarch_nll(w, b, a, g, th, r, X, lens):
    """Negative Gaussian loglik of EGARCH(1,1)-X on day-reset recursion.

    lh_t = w + b*lh_{t-1} + a*(|z_{t-1}|-E|z|) + g*z_{t-1} + sum_j th_j*X_tj,
    where X is an (n, k) exog matrix and X[pos, j] is the time-t
    conditioning value (must be known before r_t; NaN -> zero term). X of
    the first row of a day is unused (the day starts at the unconditional
    log-variance)."""
    e_abs = np.sqrt(2 / np.pi)
    k = X.shape[1]
    nll = 0.0
    pos = 0
    for d in range(len(lens)):
        lh = w / (1 - b) if abs(b) < 0.999 else 0.0
        lh = max(-50.0, min(50.0, lh))
        day_end = pos + lens[d]
        while pos < day_end:
            rt = r[pos]
            h = np.exp(lh)
            if np.isfinite(rt):
                nll += 0.5 * (lh + (rt * rt) / h)
                z = rt / np.exp(0.5 * lh)
                az = abs(z)
            else:
                z = 0.0
                az = 0.0
            xt = 0.0
            if pos + 1 < day_end:
                for j in range(k):
                    xv = X[pos + 1, j]
                    if np.isfinite(xv):
                        xt += th[j] * xv
            lh = w + b * lh + a * (az - e_abs) + g * z + xt
            lh = max(-50.0, min(50.0, lh))
            pos += 1
    return nll


def _egarch_loglik(params, r, X, lens):
    """Negative Gaussian loglik of EGARCH(1,1)(-X) on day-reset recursion."""
    w, b, a, g = params[:4]
    th = np.asarray(params[4:], float)
    if abs(b) >= 1 or a < 0:
        return np.inf
    return _egarch_nll(w, b, a, g, th, r, X, lens)


@njit(cache=True)
def _egarch_fc(w, b, a, g, th, r, X, lens):
    """One-step h_t per row (same recursion / exog convention as _egarch_nll)."""
    e_abs = np.sqrt(2 / np.pi)
    k = X.shape[1]
    h = np.empty(len(r))
    pos = 0
    for d in range(len(lens)):
        lh = w / (1 - b) if abs(b) < 0.999 else 0.0
        lh = max(-50.0, min(50.0, lh))
        day_end = pos + lens[d]
        while pos < day_end:
            rt = r[pos]
            h[pos] = np.exp(lh)
            if np.isfinite(rt):
                z = rt / np.exp(0.5 * lh)
                az = abs(z)
            else:
                z = 0.0
                az = 0.0
            xt = 0.0
            if pos + 1 < day_end:
                for j in range(k):
                    xv = X[pos + 1, j]
                    if np.isfinite(xv):
                        xt += th[j] * xv
            lh = w + b * lh + a * (az - e_abs) + g * z + xt
            lh = max(-50.0, min(50.0, lh))
            pos += 1
    return h


def egarch_fit(r_by_day: list[np.ndarray], x_by_day: list[np.ndarray] | None = None,
               n_starts: int = 8, seed: int = 0) -> dict:
    """Gaussian MLE for EGARCH(1,1)(-X) with multistart (scipy L-BFGS-B).

    x_by_day (optional): exog arrays aligned with r_by_day -- per-day 1-D
    arrays (one channel) or (n_d, k) matrices (k channels); x[t] must be
    known before r[t] is realized (see module docstring). Returns theta
    only when x_by_day is given: a scalar for one channel, a list of k
    floats for a multi-channel fit."""
    from scipy.optimize import minimize

    r, lens = _flat_days(r_by_day)
    X = _flat_x(x_by_day, lens)
    k = X.shape[1]
    has_x = k > 0
    rng = np.random.default_rng(seed)
    bounds = [(-10, 10), (0, 0.999), (0, 2), (-1, 1)]
    bounds += [(-10, 10)] * k
    rv0 = np.nanvar(np.concatenate(r_by_day)) if r_by_day else 1.0
    lv0 = np.log(rv0) if np.isfinite(rv0) and rv0 > 0 else 0.0
    starts4 = [np.array([-0.5, 0.9, 0.1, 0.0]),
               np.array([-1.0, 0.95, 0.05, 0.05]),
               np.array([-0.1, 0.8, 0.2, -0.05]),
               np.array([(1 - 0.9) * lv0, 0.9, 0.1, 0.0])]
    while len(starts4) < n_starts:
        starts4.append(np.array([rng.uniform(-3, 0), rng.uniform(0.5, 0.98),
                                 rng.uniform(0.02, 0.4),
                                 rng.uniform(-0.3, 0.3)]))
    starts = [np.r_[s, rng.uniform(-0.2, 0.2, k)] if has_x else s
              for s in starts4]
    starts[0] = np.r_[starts4[0], np.zeros(k)] if has_x else starts4[0]
    best, res = np.inf, None
    for s in starts[:n_starts]:
        r_ = minimize(_egarch_loglik, s, args=(r, X, lens),
                      method="L-BFGS-B", bounds=bounds)
        if r_.fun < best:
            best, res = r_.fun, r_
    w, b, a, g = res.x[:4]
    out = {"omega": float(w), "beta": float(b), "alpha": float(a),
           "gamma": float(g), "loglik": float(-best),
           "persistence": float(b)}
    if has_x:
        thv = [float(v) for v in res.x[4:]]
        out["theta"] = thv[0] if k == 1 else thv
    return out


def egarch_theta_se(params: dict, r_by_day: list[np.ndarray],
                    x_by_day: list[np.ndarray] | None,
                    eps: float = 1e-3):
    """Rough SE(s) of theta: sqrt(1 / d2 NLL / dtheta2) from a central
    second difference of the fitted negative loglik, per exog channel.
    Scalar for one channel, list of k for a multi-channel fit."""
    th = params.get("theta")
    if th is None or x_by_day is None:
        return np.nan
    r, lens = _flat_days(r_by_day)
    X = _flat_x(x_by_day, lens)
    k = X.shape[1]
    thv = _theta_vec(params, k)
    w, b, a, g = (params["omega"], params["beta"], params["alpha"],
                  params["gamma"])
    ses = []
    for j in range(k):
        e = np.zeros(k)
        e[j] = eps
        f0 = _egarch_nll(w, b, a, g, thv, r, X, lens)
        fp = _egarch_nll(w, b, a, g, thv + e, r, X, lens)
        fm = _egarch_nll(w, b, a, g, thv - e, r, X, lens)
        d2 = (fp - 2.0 * f0 + fm) / (eps * eps)
        ses.append(float(np.sqrt(1.0 / d2)) if d2 > 0 else np.nan)
    return ses[0] if k == 1 else ses


def egarch_forecast(params: dict, r_by_day: list[np.ndarray],
                    x_by_day: list[np.ndarray] | None = None
                    ) -> list[np.ndarray]:
    """One-step variance forecasts, recursion reset to unconditional each day."""
    w, b, a, g = params["omega"], params["beta"], params["alpha"], params["gamma"]
    r, lens = _flat_days(r_by_day)
    X = _flat_x(x_by_day, lens)
    th = _theta_vec(params, X.shape[1]) if X.shape[1] else np.zeros(0)
    h = _egarch_fc(w, b, a, g, th, r, X, lens)
    out, pos = [], 0
    for n in lens:
        out.append(h[pos:pos + n]); pos += n
    return out


def ewma_fc_n(r_by_day: list[np.ndarray], lam: float, init_var: float,
              n: int = N_TRADES,
              warm_r: list[np.ndarray] | None = None) -> list[np.ndarray]:
    """EWMA n-trade variance forecast: n * h_{i+1} (h after observing r_i).
    warm_r: see ewma_forecast (overnight carry-over of the variance state)."""
    out = []
    for h in ewma_forecast(r_by_day, lam, init_var, warm_r=warm_r):
        fc = np.full(len(h), np.nan)
        fc[:-1] = n * h[1:]
        out.append(fc)
    return out


@njit(cache=True)
def _egarch_fc_n(w, b, a, g, th, r, X, lens, n):
    """Sum of EGARCH(-X) h_{i+1..i+n} at each trade i (day-reset recursion;
    extrapolated steps use E[z]=E[|z|-c]=0 and the theta-term frozen at
    sum_j th_j*X_{i+1,j} -- the decision-point state, see module docstring)."""
    e_abs = np.sqrt(2 / np.pi)
    k = X.shape[1]
    out = np.full(len(r), np.nan)
    pos = 0
    for d in range(len(lens)):
        lh = w / (1 - b) if abs(b) < 0.999 else 0.0
        lh = max(-50.0, min(50.0, lh))
        day_end = pos + lens[d]
        while pos < day_end:
            rt = r[pos]
            if np.isfinite(rt):
                z = rt / np.exp(0.5 * lh)
                az = abs(z)
            else:
                z = 0.0
                az = 0.0
            xt = 0.0
            if pos + 1 < day_end:
                for j in range(k):
                    xv = X[pos + 1, j]
                    if np.isfinite(xv):
                        xt += th[j] * xv
            lh = w + b * lh + a * (az - e_abs) + g * z + xt
            lh = max(-50.0, min(50.0, lh))
            lhk = lh; s = np.exp(lhk)
            for kk in range(1, n):
                lhk = w + b * lhk + xt
                lhk = max(-50.0, min(50.0, lhk))
                s += np.exp(lhk)
            out[pos] = s
            pos += 1
    return out


def egarch_forecast_n(params: dict, r_by_day: list[np.ndarray],
                      x_by_day: list[np.ndarray] | None = None,
                      n: int = N_TRADES,
                      warm_r: list[np.ndarray] | None = None,
                      warm_x: list[np.ndarray] | None = None
                      ) -> list[np.ndarray]:
    """n-trade-ahead variance sum forecasts, day-reset recursion.

    warm_r/warm_x (optional): per-day arrays prepended to each day --
    the recursion then enters the day already carrying the previous
    day's log-variance state (overnight carry-over); outputs are sliced
    back to the own-day tail. Missing warm_x is NaN-padded (the theta
    term drops out for those rows)."""
    if warm_r is not None:
        r_by_day = [np.concatenate([w_, r_]) if w_ is not None else r_
                    for w_, r_ in zip(warm_r, r_by_day)]
        if x_by_day is not None:
            if warm_x is None:
                warm_x = [None] * len(warm_r)
            x_by_day = [
                np.concatenate([
                    np.asarray(wx, float) if wx is not None else
                    np.full((len(w_),) + np.asarray(x_).shape[1:], np.nan),
                    x_]) if w_ is not None else x_
                for w_, wx, x_ in zip(warm_r, warm_x, x_by_day)]
        offs = [0 if w_ is None else len(w_) for w_ in warm_r]
    else:
        offs = [0] * len(r_by_day)
    w, b, a, g = (params["omega"], params["beta"], params["alpha"],
                  params["gamma"])
    r, lens = _flat_days(r_by_day)
    X = _flat_x(x_by_day, lens)
    th = _theta_vec(params, X.shape[1]) if X.shape[1] else np.zeros(0)
    fc = _egarch_fc_n(w, b, a, g, th, r, X, lens, n)
    out, pos = [], 0
    for n_, off in zip(lens, offs):
        out.append(fc[pos + off:pos + n_]); pos += n_
    return out


def model_input(rows: pl.DataFrame, tr: pl.DataFrame) -> dict:
    """fit_models input for one day: decision rows + full trade sequence.

    Keys: rows (decision frame), r (per-trade returns), i (trade index of
    each row), flat / int (per-trade candidate exog series aligned with
    r -- raw, NOT lagged; any EGARCH-X channel must apply the causality
    lag itself)."""
    m = tr.height
    return {"rows": rows,
            "r": np.asarray(tr["r"], float),
            "i": rows["i"].to_numpy().astype(np.int64),
            "flat": np.asarray(tr["flat120"], float) if "flat120" in tr.columns
            else np.full(m, np.nan),
            "int": np.asarray(tr["tint"], float) if "tint" in tr.columns
            else np.full(m, np.nan)}


# ------------------------------------------------------------------- scoring


def fit_models(train: list[dict], test: list[dict],
               n: int = N_TRADES, n_starts: int = EGARCH_STARTS,
               seed: int = 0, warm: bool = True,
               clip_q: tuple = (0.005, 0.995),
               open_prof: np.ndarray | None = None
               ) -> tuple[pd.DataFrame, dict]:
    """Fit all models on train days, forecast test decision rows.

    Each day is model_input(rows, trades): {"rows", "r", "i", "flat",
    "int"} where r is the full per-trade return array and i the trade
    index of each row. Returns (predictions DataFrame [model,date,t,h],
    params dict); h is NaN where a model is undefined on the row --
    callers intersect. Models: NULL, EWMA, EGARCH.

    warm=True: each test day's recursion starts from the previous day's
    terminal variance (train tail for the first test day, then the
    previous test day) -- the day-boundary reset no longer discards
    overnight state. clip_q: test forecasts clipped to that quantile
    range of (calibrated train predictions u train targets) via
    clip_fc -- exploded folds can no longer poison the scores.
    open_prof (optional): open_profile() multiplier applied to the
    EWMA/EGARCH forecasts of the first len(open_prof) rows of each test
    day -- the deterministic session-open vol spike is a seasonal
    prior; the recursions otherwise under-predict the first ~20 rows.
    """
    def cols(d, name):
        return [x["rows"][name].to_numpy() for x in d]

    r_tr = [d["r"] for d in train]; i_tr = [d["i"] for d in train]
    y_tr = cols(train, "rv")
    r_te = [d["r"] for d in test]; i_te = [d["i"] for d in test]
    ytr = np.concatenate(y_tr) if y_tr else np.array([0.0])
    mean_rv = float(np.nanmean(ytr))

    flat_r = np.concatenate([r[np.isfinite(r)] for r in r_tr]) \
        if r_tr else np.array([1.0])
    init = float(np.nanvar(flat_r))
    if not np.isfinite(init) or init <= 0:
        init = float(np.nanmean(ytr)) / n if np.isfinite(mean_rv) else 1.0

    def at_rows(fc_by_day, i_by_day):
        return np.concatenate([np.asarray(fc[i], float)
                               for fc, i in zip(fc_by_day, i_by_day)])

    # EWMA: lambda by train QLIKE* of the calibrated n-trade forecast
    lam, c_ewma, best_q = EWMA_LAMBDAS[0], 1.0, np.inf
    for l in EWMA_LAMBDAS:
        raw = at_rows(ewma_fc_n(r_tr, l, init, n), i_tr)
        m = np.isfinite(raw) & np.isfinite(ytr) & (raw > 0)
        if not m.any():
            continue
        c = float(np.mean(ytr[m]) / np.mean(raw[m]))
        q = float(np.mean(qlike_star(ytr[m], c * raw[m])))
        if q < best_q:
            lam, c_ewma, best_q = l, c, q

    eg = egarch_fit(r_tr, n_starts=n_starts, seed=seed)
    raw_eg = at_rows(egarch_forecast_n(eg, r_tr, n=n), i_tr)
    m = np.isfinite(raw_eg) & np.isfinite(ytr) & (raw_eg > 0)
    c_eg = float(np.mean(ytr[m]) / np.mean(raw_eg[m])) if m.any() else 1.0
    warm_r = ([r_tr[-1]] + list(r_te[:-1])) if (warm and r_tr) else None
    ewma_te = ewma_fc_n(r_te, lam, init, n, warm_r=warm_r)
    eg_te = egarch_forecast_n(eg, r_te, n=n, warm_r=warm_r)
    if clip_q is not None:
        raw_e_tr = at_rows(ewma_fc_n(r_tr, lam, init, n), i_tr)
        ref_e = np.concatenate([c_ewma * raw_e_tr, ytr])
        ref_g = np.concatenate([c_eg * raw_eg, ytr])

    rows = []
    for di, d in enumerate(test):
        rr = d["rows"]; nn = rr.height
        t = rr["t"].to_numpy()
        date = rr["date"][0] if "date" in rr.columns else di
        raw_e = ewma_te[di][i_te[di]]
        raw_g = eg_te[di][i_te[di]]
        h_e = np.where(np.isfinite(raw_e), c_ewma * raw_e, np.nan)
        h_g = np.where(np.isfinite(raw_g), c_eg * raw_g, np.nan)
        if clip_q is not None:
            h_e = clip_fc(h_e, ref_e, *clip_q)
            h_g = clip_fc(h_g, ref_g, *clip_q)
        if open_prof is not None:
            kk = min(len(open_prof), nn)
            h_e[:kk] *= open_prof[:kk]
            h_g[:kk] *= open_prof[:kk]
        cand = {
            "NULL": np.full(nn, mean_rv),
            "EWMA": h_e,
            "EGARCH": h_g,
        }
        for model, h in cand.items():
            rows.append(pd.DataFrame({"model": model, "date": date,
                                      "t": t, "h": h}))
    preds = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["model", "date", "t", "h"])
    params = {"mean_rv": mean_rv, "c_ewma": c_ewma, "c_eg": c_eg,
              "lambda": lam, "egarch": eg,
              "init_var": init}
    return preds, params


def _egarch_z(params: dict, r_by_day: list[np.ndarray],
              x_by_day: list[np.ndarray] | None = None) -> np.ndarray:
    """Standardized residuals z_t = r_t / sqrt(h_t) of a fitted EGARCH(-X)."""
    h = egarch_forecast(params, r_by_day, x_by_day=x_by_day)
    r = np.concatenate(r_by_day); hh = np.concatenate(h)
    m = np.isfinite(r) & (hh > 0)
    z = np.full(len(r), np.nan)
    z[m] = r[m] / np.sqrt(hh[m])
    return z


def mz_ols(y: np.ndarray, h: np.ndarray) -> dict:
    """Mincer-Zarnowitz: y = a + b h. h is winsorized to its own
    [p1, p99] first -- one exploded forecast otherwise dominates the
    OLS slope (and floods the log with RankWarnings)."""
    m = np.isfinite(y) & np.isfinite(h)
    if m.sum() < 3 or np.std(h[m]) == 0:
        return {"mz_a": np.nan, "mz_b": np.nan, "mz_r2": np.nan}
    lo, hi = np.quantile(h[m], [0.01, 0.99])
    hw = np.clip(h[m], lo, hi)
    b, a = np.polyfit(hw, y[m], 1)
    r = np.corrcoef(y[m], hw)[0, 1]
    return {"mz_a": float(a), "mz_b": float(b), "mz_r2": float(r ** 2)}


def avail_rows(i_rows: np.ndarray, n: int) -> np.ndarray:
    """Delayed-feedback schedule for forward-window targets.

    Row j's target RV_n covers trades i_j+1..i_j+n, so it is known only
    once trade i_j+n has printed: avail[j] = first row k with
    i_k >= i_j + n (len(i_rows) if the window outlives the frame).
    Feed to combine.*_combine(avail=...) / aci_band(avail=...)."""
    i_rows = np.asarray(i_rows, dtype=np.int64)
    return np.searchsorted(i_rows, i_rows + int(n), side="left")


def ma_rv_baseline(t: np.ndarray, avail: np.ndarray, rv: np.ndarray,
                   t_eq_s: float, warm: int = 20, state: dict | None = None,
                   win_pts: int = 0,
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                              np.ndarray, dict]:
    """Trailing moving average of realized RV -- the dumb benchmark
    for the NGB pipeline.

    At decision row i the forecast pools rv_j of rows j whose forward
    window already closed (avail[j] <= i). Two pool modes:

    - ``win_pts > 0``: the last ``win_pts`` revealed points (count
      window; adapts to bursty row spacing).
    - otherwise: points with ``t_j`` within the last ``t_eq_s``
      seconds (time window).

    Emits (mean, q10, q90) of that pool in RV units; rows with fewer
    than ``warm`` pool points emit NaN and are flagged warm. ``state``
    carries revealed (t, rv) points across days -- rows whose avail
    never fired during a day are auto-revealed at function end (their
    window outlived the day, so next day they are known)."""
    t = np.asarray(t, np.int64); rv = np.asarray(rv, float)
    av = np.asarray(avail, np.int64)
    T = len(rv)
    if state is None or not state:
        state = {'tq': collections.deque(), 'vq': collections.deque()}
    tq, vq = state['tq'], state['vq']
    mean = np.full(T, np.nan); q10 = np.full(T, np.nan)
    q90 = np.full(T, np.nan); warm_f = np.ones(T, bool)
    k = 0
    cut = np.int64(t_eq_s * NS_PER_S)
    for i in range(T):
        while k < T and av[k] <= i:
            if np.isfinite(rv[k]):
                tq.append(t[k]); vq.append(rv[k])
            k += 1
        if win_pts > 0:
            while len(vq) > win_pts:
                tq.popleft(); vq.popleft()
        else:
            lim = t[i] - cut
            while tq and tq[0] < lim:
                tq.popleft(); vq.popleft()
        if len(vq) >= warm:
            v = np.fromiter(vq, float)
            mean[i] = v.mean()
            q10[i], q90[i] = np.quantile(v, [0.10, 0.90])
            warm_f[i] = False
    while k < T:          # windows outliving the day reveal overnight
        if np.isfinite(rv[k]):
            tq.append(t[k]); vq.append(rv[k])
        k += 1
    if win_pts > 0:
        while len(vq) > win_pts:
            tq.popleft(); vq.popleft()
    return mean, q10, q90, warm_f, state


def mid_rv_grid(t_g: np.ndarray, mid_g: np.ndarray, win_pts: int,
                min_frac: float = 0.5, bp: float = 1e4) -> np.ndarray:
    """Trailing realized variance on a uniform time grid: sum of
    squared one-step log-mid changes over the last ``win_pts`` grid
    steps, in the repo's ``bp``-scaled units (bp=1e4 -> bps^2, same as
    clocks logmid). Steps with a missing/gapped mid are excluded; a
    grid point emits NaN until at least ``min_frac * win_pts`` valid
    returns lie inside its window."""
    r2 = (bp * np.diff(np.log(mid_g))) ** 2
    ok = np.isfinite(r2)
    C = np.r_[0.0, np.cumsum(np.where(ok, r2, 0.0))]
    N = np.r_[0, np.cumsum(ok)]
    n = len(mid_g)
    rv = np.full(n, np.nan)
    k = np.arange(win_pts, n)
    c = N[k] - N[k - win_pts]
    good = c >= max(1, int(win_pts * min_frac))
    rv[k[good]] = (C[k] - C[k - win_pts])[good]
    return rv


def rv_ratio_band(avail: np.ndarray, y: np.ndarray, f: np.ndarray,
                  win_pts: int = 2000, warm: int = 50,
                  state: dict | None = None,
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Dumb conformal band around forecast ``f``: trailing q10/q90 of
    the revealed ratio ``y_j / f_j`` (avail[j] <= i, last ``win_pts``
    points). Band = f_i * [q10, q90]; rows before ``warm`` pool points
    emit NaN and are flagged. ``state`` carries the ratio pool across
    days; unrevealed rows are auto-revealed at function end."""
    y = np.asarray(y, float); f = np.asarray(f, float)
    av = np.asarray(avail, np.int64)
    T = len(y)
    if state is None or not state:
        state = {'q': collections.deque()}
    dq = state['q']
    lo = np.full(T, np.nan); hi = np.full(T, np.nan)
    wf = np.ones(T, bool)
    k = 0
    for i in range(T):
        while k < T and av[k] <= i:
            r = y[k] / f[k] if (np.isfinite(y[k]) and np.isfinite(f[k])
                                and f[k] > 0) else np.nan
            if np.isfinite(r) and r > 0:
                dq.append(r)
            k += 1
        while len(dq) > win_pts:
            dq.popleft()
        if len(dq) >= warm:
            q = np.quantile(np.fromiter(dq, float), [0.10, 0.90])
            lo[i], hi[i] = f[i] * q[0], f[i] * q[1]
            wf[i] = False
    while k < T:
        r = y[k] / f[k] if (np.isfinite(y[k]) and np.isfinite(f[k])
                            and f[k] > 0) else np.nan
        if np.isfinite(r) and r > 0:
            dq.append(r)
        k += 1
    while len(dq) > win_pts:
        dq.popleft()
    return lo, hi, wf, state


def aci_band(s: np.ndarray, avail: np.ndarray | None = None,
             alpha0: float = 0.10, gamma: float = 0.01,
             window: int = 2000, warm: int = 50
             ) -> tuple[np.ndarray, np.ndarray]:
    """Adaptive conformal radius on nonconformity scores s (log-scale).

    Row t emits Q_t = quantile(scores of rows j with avail[j] <= t,
    1 - alpha_t) over the last `window` of them; alpha is updated with
    err_j = s_j > Q_j only once s_j is observable (avail[j]).
    avail=None -> legacy one-step feedback. Returns (Q, err) with
    Q = inf / err = False during warm-up."""
    s = np.asarray(s, float)
    T = len(s)
    av = np.arange(1, T + 1) if avail is None else np.asarray(avail)
    Q = np.full(T, np.inf)
    alpha, hist, k = alpha0, [], 0
    for t in range(T):
        while k < T and av[k] <= t:
            if np.isfinite(s[k]):
                hist.append(s[k])
                e = float(s[k] > Q[k]) if np.isfinite(Q[k]) else alpha0
                alpha = min(max(alpha + gamma * (alpha0 - e), 0.01), 0.5)
            k += 1
        if len(hist) >= warm:
            Q[t] = float(np.quantile(hist[-window:], 1 - alpha))
    err = np.isfinite(Q) & np.isfinite(s) & (s > Q)
    return Q, err


def dm_stat(loss_a: np.ndarray, loss_b: np.ndarray, lag: int = 1) -> float:
    """Diebold-Mariano t on paired loss differences, Newey-West lag `lag`."""
    d = np.asarray(loss_a) - np.asarray(loss_b)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < lag + 2 or np.all(d == d[0]):
        return 0.0 if n < lag + 2 or np.std(d) == 0 else np.nan
    g0 = np.mean((d - d.mean()) ** 2)
    s = g0
    for l in range(1, lag + 1):
        s += 2 * (1 - l / (lag + 1)) * np.mean(
            (d[l:] - d.mean()) * (d[:-l] - d.mean()))
    if s <= 0:
        return 0.0
    return float(d.mean() / np.sqrt(s / n))


def decile_curve(y: np.ndarray, h: np.ndarray,
                 edges: np.ndarray) -> np.ndarray:
    """E[y | forecast bucket]/E[y]; edges = train decile cut points."""
    b = np.searchsorted(edges, h)
    out = np.full(len(edges) + 1, np.nan)
    my = np.nanmean(y) if len(y) else np.nan
    for k in range(len(out)):
        m = (b == k) & np.isfinite(y)
        if m.any():
            out[k] = np.nanmean(y[m]) / my
    return out


def eval_frame(rows: pd.DataFrame, ycol: str = "rv", hcol: str = "h",
               day_col: str = "date") -> dict:
    """Common evaluation for one (symbol, H, model) forecast block."""
    y = rows[ycol].to_numpy(float); h = rows[hcol].to_numpy(float)
    m = np.isfinite(y) & np.isfinite(h) & (h > 0)
    y, h = y[m], h[m]
    ql = qlike_star(y, h)
    out = {"n": int(m.sum()), "qlike_star": float(np.mean(ql)) if m.any() else np.nan,
           "qlike": float(np.nanmean(qlike(y, h))),
           "mse": float(np.mean((y - h) ** 2)) if m.any() else np.nan,
           "corr": float(np.corrcoef(y, h)[0, 1]) if m.sum() > 2 and h.std() > 0 else np.nan}
    out.update(mz_ols(y, h))
    return out
