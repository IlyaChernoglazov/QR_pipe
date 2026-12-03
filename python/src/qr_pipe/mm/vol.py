"""Volatility forecasting: three methods under one walk-forward protocol.

Common target for every model: realized variance RV_H(t) = sum of squared
1-second log-mid returns over (t, t+H] on a non-overlapping wall-clock
decision grid inside tradable segments. Predictors are built in each
method's own clock but scored on the same rows:

  - SINGHA (arXiv 2512.15720): 15-state Markov transition entropy in TRADE
    clock (one step per timestamp containing >=1 deduped trade).
  - LI (Entropy 2024, 26, 24): thermodynamic temperature / entropy
    production in EVENT clock; active depth delta and scaling g are fitted
    per fold (see fit_delta / fit_g -- our adaptation of eqs. 15-16).
  - VERTOX ("Volatility forecasting from HFT"): EWMA and EGARCH(1,1) on
    H-bar returns in TIME clock.

Sample: only universe-manifest symbol-days; the store's day file holds the
previous evening session, so session_mask keeps packets/events whose MSK
calendar date is D or prev(D) (largest store partition < D). Segments =
tradable segments split at >GAP_SPLIT_S pauses, exactly as clocks.py v7.

The per-day cache stores (a) a 1-second mark frame (delta-independent
features) and (b) a per-packet Li frame with KE/PE ingredients for every
candidate depth delta in 1..D_max, so delta and g can be fitted on the
training fold and DeltaS recomputed without rebuilding raw data.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from numba import njit

from . import clocks, data, regimes
from .config import MMConfig
from .tape import ADD, ASK, BID, CANCEL, TRADE

NS_PER_S = clocks.NS_PER_S
MSK_OFFSET_NS = clocks.MSK_OFFSET_NS
DAY_NS = clocks.DAY_NS

VOL_VERSION = "v4"  # v4: 20-level LOB, trade-clock entropy, Htc120
HORIZONS_S = (10, 30, 60)
ENT_WIN = "120s"                  # Singha transition/volume window on 1s grid
LV_WIN_NS = 10 * NS_PER_S         # Li local-volatility / dS trailing window
G_WIN_NS = 60 * NS_PER_S          # g calibration window
EWMA_LAMBDAS = tuple(np.round(np.arange(0.80, 0.996, 0.005), 3))
DELTA_MAX_CAP = 50                # hard bound on candidate depth in ticks
LOB_LEVELS = 20                   # book depth replayed for Li ingredients


# ------------------------------------------------------------------- sample

def _ord(day: str) -> int:
    return _date.fromisoformat(day).toordinal()


def session_mask(ts_ns: np.ndarray, day: str, prev_day: str | None) -> np.ndarray:
    """Keep timestamps whose MSK calendar date is ``day`` or ``prev_day``
    (the previous store partition). prev_day may be None -> only ``day``."""
    keep = {_ord(day)}
    if prev_day is not None:
        keep.add(_ord(prev_day))
    epoch_ord = 719163  # toordinal() of 1970-01-01
    msk_ord = (np.asarray(ts_ns, dtype=np.int64) + MSK_OFFSET_NS) // DAY_NS
    return np.isin(msk_ord + epoch_ord, sorted(keep))


def prev_store_day(cfg: MMConfig, day: str) -> str | None:
    """Largest store partition strictly before ``day`` (None if none)."""
    days = [d for d in data.trading_days(cfg) if d < day]
    return days[-1] if days else None


def packet_frame(cfg: MMConfig, day: str, symbol: str,
                 prev_day: str | None = None) -> dict:
    """Session-filtered packet grid (clocks v7 semantics).

    Same arrays as clocks.event_frame plus ``seg`` built AFTER dropping
    non-session packets/events and splitting tradable segments at
    > GAP_SPLIT_S holes. Also returns per-packet deduped trade volume
    and the kept raw-event timestamps / trade-event index needed by the
    Li event-clock ingredients.
    """
    if prev_day is None:
        prev_day = prev_store_day(cfg, day)

    tape = data.load_raw_tape(cfg, day, symbol)
    keep_ev = session_mask(tape.ts, day, prev_day)
    keep_leg = clocks.dedupe_trade_legs(tape)
    ev_ts = tape.ts[keep_ev & keep_leg]
    ev_trade = np.cumsum(
        (tape.action[keep_ev & keep_leg] == TRADE)
        & (tape.trade_id[keep_ev & keep_leg] != -1))
    ev_trvol = np.where(
        (tape.action == TRADE) & (tape.trade_id != -1) & keep_leg,
        tape.volume, 0)[keep_ev]

    packets = data.load_packets(cfg, day, symbol, clocks.PACKET_COLS)
    pts = packets["ts_ns"].cast(pl.Int64).to_numpy()
    pm = session_mask(pts, day, prev_day)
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

    e_idx = np.searchsorted(ev_ts, pts, "right")
    cum_events = e_idx.astype(np.int64)
    cum_trades = np.where(e_idx > 0, ev_trade[np.clip(e_idx - 1, 0, None)], 0)
    cum_trvol = np.cumsum(ev_trvol)
    cum_trvol = np.where(e_idx > 0, cum_trvol[np.clip(e_idx - 1, 0, None)], 0)
    cum_trvol = cum_trvol.astype(np.int64)

    seg_start = np.flatnonzero(np.r_[True, np.diff(seg) != 0])
    seg_end = np.r_[seg_start[1:] - 1, len(seg) - 1] if len(seg_start) else seg_start
    dur = pts[seg_end] - pts[seg_start]
    tradable_s = float(dur[trad[seg_start]].sum() / NS_PER_S) if len(dur) else 0.0

    # raw events kept by session (incl. later legs) for KE; packet index
    # each event belongs to (-1 when beyond the last packet)
    ev_all_ts = tape.ts[keep_ev]
    ev_pkt = np.searchsorted(pts, ev_all_ts, "left")  # event at ts_p -> packet p
    in_seg = ev_pkt < len(pts)

    return {
        "ts": pts, "seg": seg, "valid": ok, "trad": trad,
        "bid": bid / tick_sc, "ask": ask / tick_sc,   # in ticks
        "mid": mid, "mid_px": mid_px,
        "cum_events": cum_events, "cum_trades": cum_trades,
        "cum_trvol": cum_trvol,
        "ev_ts": ev_ts,              # deduped event ts (session)
        "ev_all_ts": ev_all_ts,      # all session event ts
        "ev_pkt": np.where(in_seg, ev_pkt, -1),  # packet of each event, -1 outside
        "tape": tape, "keep_ev": keep_ev,
        "tradable_s": tradable_s,
        "n_gap_splits": n_gap_splits, "gap_s_removed": gap_s_removed,
        "n_events_total": int(len(ev_ts)),
        "n_trades_total": int(ev_trade[-1]) if len(ev_trade) else 0,
        "n_dropped_session": int((~pm).sum()),
    }


# ------------------------------------------------------------------ 1s grid

def mark_grid(ts: np.ndarray, seg: np.ndarray, valid: np.ndarray,
              step_ns: int = NS_PER_S) -> tuple[np.ndarray, np.ndarray]:
    """Marks = segment start + k*step for every VALID segment, mark <= seg end."""
    mk, ms = [], []
    start = np.flatnonzero(np.r_[True, np.diff(seg) != 0])
    end = np.r_[start[1:] - 1, len(seg) - 1] if len(start) else start
    for a, b in zip(start, end):
        if not valid[a]:
            continue
        g = ts[a] + np.arange(0, ts[b] - ts[a] + 1, step_ns, dtype=np.int64)
        mk.append(g)
        ms.append(np.full(len(g), seg[a], np.int64))
    if not mk:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    return np.concatenate(mk), np.concatenate(ms)


def asof_in_seg(src_ts: np.ndarray, src_seg: np.ndarray, src_val: np.ndarray,
                q_ts: np.ndarray, q_seg: np.ndarray) -> np.ndarray:
    """Last src value with ts <= q inside the same segment (NaN if none)."""
    idx = np.searchsorted(src_ts, q_ts, "right") - 1
    hit = (idx >= 0) & (idx < len(src_seg)) & (src_seg[np.clip(idx, 0, None)] == q_seg)
    out = np.full(len(q_ts), np.nan)
    out[hit] = src_val[idx[hit]]
    return out


def trade_entropy(fr: dict, w: int = 120, min_transitions: int = 60,
                  min_volume_obs: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Singha entropy adapted to the TRADE clock (MOEX has 58-92% empty
    seconds on the 1s grid, where the paper's H120 measures inactivity).

    One observation per packet containing >=1 deduped trade; state = sign
    of mid change vs the previous trade packet (same segment) x quintile
    of the packet's aggressive volume among the trailing ``w`` trade
    packets; transition window ``w`` rows, reset per segment.
    Returns (tr_ts, tr_seg, H_tr) on the trade-packet grid.
    """
    ts, seg = fr["ts"], fr["seg"]
    is_tr = np.diff(np.r_[np.int64(0), fr["cum_trades"]]) > 0
    is_tr &= fr["valid"]
    tr_ts, tr_seg = ts[is_tr], seg[is_tr]
    tr_mid = fr["mid_px"][is_tr]
    tr_vol = np.diff(np.r_[np.int64(0), fr["cum_trvol"]])[is_tr]
    H = np.full(len(tr_ts), np.nan)
    bnd = np.flatnonzero(np.r_[True, np.diff(tr_seg) != 0])
    bnd = np.r_[bnd, len(tr_ts)]
    for a, b in zip(bnd[:-1], bnd[1:]):
        if b - a < 2:
            continue
        idx = pd.DatetimeIndex(tr_ts[a:b])
        h = regimes.markov_transition_entropy(
            pd.Series(tr_mid[a:b], index=idx),
            volume=pd.Series(tr_vol[a:b].astype(float), index=idx),
            window=w, volume_window=w,
            min_transitions=min_transitions,
            min_volume_obs=min_volume_obs)
        H[a:b] = h.to_numpy()
    return tr_ts, tr_seg, H


def mark_entropy(mk_ts: np.ndarray, mk_seg: np.ndarray, mid: np.ndarray,
                 vol_s: np.ndarray, window: str = ENT_WIN,
                 volume_window: str = ENT_WIN,
                 min_transitions: int = 10,
                 min_volume_obs: int = 5) -> np.ndarray:
    """Singha entropy on the 1-second grid, per segment.

    State = sign of 1s mid change x quintile of volume traded in that second
    (trailing ``volume_window`` empirical quantiles); transition window
    ``window`` (timedelta), step 1s -- the paper's definition."""
    H = np.full(len(mk_ts), np.nan)
    bnd = np.flatnonzero(np.r_[True, np.diff(mk_seg) != 0])
    bnd = np.r_[bnd, len(mk_ts)]
    for a, b in zip(bnd[:-1], bnd[1:]):
        if b - a < 2:
            continue
        idx = pd.DatetimeIndex(mk_ts[a:b])
        h = regimes.markov_transition_entropy(
            pd.Series(mid[a:b], index=idx),
            volume=pd.Series(np.asarray(vol_s[a:b], float), index=idx),
            window=window, volume_window=volume_window,
            min_transitions=min_transitions,
            min_volume_obs=min_volume_obs)
        H[a:b] = h.to_numpy()
    return H


def _load_lob(fp: Path, symbol: str, ts_min: int, ts_max: int,
              levels: int) -> dict:
    """LOB snapshots for one symbol from ``fp`` (lazy, symbol filtered)."""
    import pyarrow.dataset as ds
    import pyarrow.compute as pc

    if not fp.exists():
        return {"ts": np.empty(0, np.int64), "bid_px": np.empty((0, levels)),
                "bid_qty": np.empty((0, levels)),
                "ask_px": np.empty((0, levels)),
                "ask_qty": np.empty((0, levels))}
    cols = ["ts_ns"] + [f"{s}_{k}_{l}" for s in ("bid", "ask")
                        for k in ("px", "qty") for l in range(1, levels + 1)]
    table = ds.dataset(str(fp), format="parquet").to_table(
        columns=cols, filter=pc.field("symbol") == symbol)
    d = {n: table[n].to_numpy() for n in table.column_names}
    ts = d["ts_ns"].astype("datetime64[ns]").astype(np.int64)
    m = (ts >= ts_min) & (ts <= ts_max)
    d = {n: v[m] for n, v in d.items()}
    order = np.argsort(d["ts_ns"], kind="stable")
    return {
        "ts": ts[m][order].astype(np.int64),
        "bid_px": np.stack([d[f"bid_px_{l}"][order] for l in range(1, levels + 1)], 1),
        "bid_qty": np.stack([d[f"bid_qty_{l}"][order] for l in range(1, levels + 1)], 1),
        "ask_px": np.stack([d[f"ask_px_{l}"][order] for l in range(1, levels + 1)], 1),
        "ask_qty": np.stack([d[f"ask_qty_{l}"][order] for l in range(1, levels + 1)], 1),
    }


def li_ingredients(fr: dict, cfg: MMConfig, day: str, symbol: str,
                   lob_file: Path | None = None,
                   levels: int = LOB_LEVELS) -> dict:
    """Per-packet Li ingredients for every candidate delta 1..D.

    KE_k(delta): sum over add/cancel events in packet k of 0.5*s*v^2 for
    events inside the active area [b-d, a+d] around the PREVIOUS packet's
    best bid b / ask a (all in ticks). f_bid/f_ask/V_bid/V_ask from the
    last LOB snapshot <= packet ts (``levels`` levels; default file is the
    10-level store, or a 20-level replay from ensure_lob20). D = min
    contiguous tick coverage over the day, capped at DELTA_MAX_CAP.
    """
    ts, seg = fr["ts"], fr["seg"]
    bid_t, ask_t = fr["bid"], fr["ask"]
    n = len(ts)
    if n == 0:
        return {"ts": ts, "seg": seg, "mid_ticks": np.empty(0),
                "dmid_ticks": np.empty(0), "cov": np.empty(0, np.int64),
                "ke": np.empty((0, 0)), "fb": np.empty((0, 0)),
                "fa": np.empty((0, 0)), "vb": np.empty((0, 0)),
                "va": np.empty((0, 0)),
                "cum_trades": np.empty(0, np.int64),
                "cum_trvol": np.empty(0, np.int64), "d_max": 0}
    # previous packet's book within the same segment (book BEFORE events)
    prev_same = np.diff(seg, prepend=seg[0] - 1) == 0
    prev_b = np.where(prev_same, np.r_[bid_t[0], bid_t[:-1]], bid_t)
    prev_a = np.where(prev_same, np.r_[ask_t[0], ask_t[:-1]], ask_t)

    if lob_file is None:
        lob_file = (cfg.store / "lob_snapshots" / f"market={cfg.market}"
                    / f"date={day}" / "part-0.parquet")
        levels = min(levels, 10)
    lob = _load_lob(lob_file, symbol, int(ts[0]), int(ts[-1]), levels)
    si = np.searchsorted(lob["ts"], ts, "right") - 1
    has = si >= 0
    si_c = np.clip(si, 0, None)
    if len(lob["ts"]):
        tick_sc = cfg.tick_scaled(symbol)
        bp = lob["bid_px"][si_c] / tick_sc
        ap = lob["ask_px"][si_c] / tick_sc
        bq = lob["bid_qty"][si_c].astype(np.float64)
        aq = lob["ask_qty"][si_c].astype(np.float64)
        snap_b1 = np.where(has, bp[:, 0], bid_t)
        snap_a1 = np.where(has, ap[:, 0], ask_t)
        # depth covered by the 10 stored levels, in ticks
        cov_b = np.where(has, snap_b1 - bp[:, -1], np.inf)
        cov_a = np.where(has, ap[:, -1] - snap_a1, np.inf)
        cov = np.minimum(cov_b, cov_a)
    else:
        bp = np.zeros((n, levels)); ap = np.zeros((n, levels))
        bq = np.zeros((n, levels)); aq = np.zeros((n, levels))
        snap_b1, snap_a1 = bid_t, ask_t
        cov = np.full(n, np.inf)
    cov_pk = np.where(np.isfinite(cov), cov, DELTA_MAX_CAP)
    d_max = int(max(1, min(DELTA_MAX_CAP, cov_pk.min() if n else 1)))

    # per-packet potential forces AND volume-in-depth for delta = 1..d_max
    fb = np.zeros((n, d_max)); fa = np.zeros((n, d_max))
    vb = np.zeros((n, d_max)); va = np.zeros((n, d_max))
    db = snap_b1[:, None] - bp          # distance of level l below best bid
    da = ap - snap_a1[:, None]          # distance above best ask
    for di in range(1, d_max + 1):
        mb = (db <= di) & np.isfinite(db)
        ma = (da <= di) & np.isfinite(da)
        fb[:, di - 1] = (bq * np.where(mb, db + di, 0.0)).sum(1)
        fa[:, di - 1] = (aq * np.where(ma, da + di, 0.0)).sum(1)
        vb[:, di - 1] = np.where(mb, bq, 0.0).sum(1)
        va[:, di - 1] = np.where(ma, aq, 0.0).sum(1)

    # KE per packet per delta from session events (ADD/CANCEL only)
    tape, kev = fr["tape"], fr["keep_ev"]
    pk = fr["ev_pkt"]
    act = tape.action[kev]
    side = tape.side[kev]
    prc = tape.price[kev].astype(np.float64) / cfg.tick_scaled(symbol)
    vol = tape.volume[kev].astype(np.float64)
    ok_ev = pk >= 0
    pk, act, side, prc, vol = pk[ok_ev], act[ok_ev], side[ok_ev], prc[ok_ev], vol[ok_ev]
    pb = prev_b[np.clip(pk, 0, n - 1)]
    pa = prev_a[np.clip(pk, 0, n - 1)]
    is_ac = (act == ADD) | (act == CANCEL)
    ke = np.zeros((n, d_max))
    for di in range(1, d_max + 1):
        vel_b = prc - (pb - di)
        vel_a = (pa + di) - prc
        inb = is_ac & (side == BID) & (vel_b >= 0)
        ina = is_ac & (side == ASK) & (vel_a >= 0)
        contrib = np.where(inb, 0.5 * vol * vel_b * vel_b, 0.0) \
                + np.where(ina, 0.5 * vol * vel_a * vel_a, 0.0)
        np.add.at(ke[:, di - 1], pk, contrib)

    dmid = np.where(prev_same, np.r_[np.nan, np.diff(fr["mid"])], np.nan)
    return {"ts": ts, "seg": seg, "mid_ticks": fr["mid"].copy(),
            "dmid_ticks": dmid, "cov": cov_pk.astype(np.int64),
            "ke": ke, "fb": fb, "fa": fa, "vb": vb, "va": va,
            "cum_trades": fr["cum_trades"], "cum_trvol": fr["cum_trvol"],
            "d_max": d_max}


def trailing_sum(pkt_ts: np.ndarray, val: np.ndarray,
                 q_ts: np.ndarray, win_ns: int) -> np.ndarray:
    """Sum of per-packet ``val`` (NaN->0) with ts in (q-win, q]."""
    cs = np.r_[0.0, np.cumsum(np.where(np.isfinite(val), val, 0.0))]
    hi = np.searchsorted(pkt_ts, q_ts, "right")
    lo = np.searchsorted(pkt_ts, q_ts - win_ns, "right")
    return cs[hi] - cs[lo]


def build_day(cfg: MMConfig, day: str, symbol: str,
              prev_day: str | None = None,
              lob_file: Path | None = None,
              lob_levels: int = LOB_LEVELS) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Build the cached (marks, li) frames for one symbol-day."""
    fr = packet_frame(cfg, day, symbol, prev_day)
    ts, seg, valid = fr["ts"], fr["seg"], fr["valid"]

    mk_ts, mk_seg = mark_grid(ts, seg, valid)
    mid_m = asof_in_seg(ts[valid], seg[valid], fr["mid_px"][valid],
                        mk_ts, mk_seg)
    r1 = np.full(len(mk_ts), np.nan)
    same = np.diff(mk_seg, prepend=mk_seg[0] - 1) == 0
    ok1 = same[1:] & np.isfinite(mid_m[1:]) & np.isfinite(mid_m[:-1])
    r1[1:][ok1] = 1e4 * np.diff(np.log(np.where(mid_m > 0, mid_m, np.nan)))[ok1]
    r1[~same] = np.nan

    cols = {
        "ts": mk_ts, "seg": mk_seg,
        "hour_msk": ((mk_ts + MSK_OFFSET_NS) // (3600 * NS_PER_S)) % 24,
        "mid": mid_m, "r1": r1,
    }
    # deduped trade volume per mark-second (causal)
    trvol_pkt = np.diff(np.r_[np.int64(0), fr["cum_trvol"]]) * valid
    vol_s = trailing_sum(ts, trvol_pkt.astype(float), mk_ts, NS_PER_S)
    cols["vol_s"] = vol_s
    cols["H120"] = mark_entropy(mk_ts, mk_seg, mid_m, vol_s)
    tr_ts, tr_seg, H_tr = trade_entropy(fr)
    cols["Htc120"] = asof_in_seg(tr_ts, tr_seg, H_tr, mk_ts, mk_seg)
    last_tr = asof_in_seg(tr_ts, tr_seg, tr_ts.astype(float), mk_ts, mk_seg)
    cols["tc_age_s"] = (mk_ts - last_tr) / NS_PER_S
    is_tr = np.diff(np.r_[np.int64(0), fr["cum_trades"]]) > 0
    is_tr &= fr["valid"]
    tr_mid = fr["mid_px"][is_tr]
    dtr = np.diff(tr_mid, prepend=np.nan)
    dtr[np.r_[True, np.diff(tr_seg) != 0]] = np.nan
    cols["tc_flat"] = asof_in_seg(tr_ts, tr_seg, (dtr == 0).astype(float),
                                  mk_ts, mk_seg)

    li = li_ingredients(fr, cfg, day, symbol,
                        lob_file=lob_file, levels=lob_levels)
    pts = li["ts"]
    # LV: mean over packets in (t-10s, t] of dmid^2 (ticks)
    cs_dm = np.where(np.isfinite(li["dmid_ticks"]), li["dmid_ticks"], 0.0)
    hi = np.searchsorted(pts, mk_ts, "right")
    lo = np.searchsorted(pts, mk_ts - LV_WIN_NS, "right")
    cnt = np.maximum(hi - lo, 1)
    cols["lv_10"] = np.sqrt(trailing_sum(pts, cs_dm ** 2, mk_ts, LV_WIN_NS) / cnt)
    cols["n_ev_10"] = (np.searchsorted(fr["ev_ts"], mk_ts, "right")
                       - np.searchsorted(fr["ev_ts"], mk_ts - LV_WIN_NS, "right")).astype(np.int64)
    # deduped trade event timestamps (session-filtered already via keep_ev)
    tape = fr["tape"]; kev = fr["keep_ev"]; kleg = clocks.dedupe_trade_legs(tape)
    tr_ts_ev = tape.ts[kev & kleg & (tape.action == TRADE) & (tape.trade_id != -1)]
    cols["n_tr_10"] = (np.searchsorted(tr_ts_ev, mk_ts, "right")
                       - np.searchsorted(tr_ts_ev, mk_ts - LV_WIN_NS, "right")).astype(np.int64)

    marks = pl.DataFrame(cols).with_columns(
        pl.lit(day).alias("date"), pl.lit(symbol).alias("symbol"))
    li_df = pl.DataFrame({
        "ts": pts, "seg": li["seg"], "mid_ticks": li["mid_ticks"],
        "dmid_ticks": li["dmid_ticks"], "cov": li["cov"],
        "cum_trades": li["cum_trades"], "cum_trvol": li["cum_trvol"],
        "ke": [list(map(float, r)) for r in li["ke"]],
        "fb": [list(map(float, r)) for r in li["fb"]],
        "fa": [list(map(float, r)) for r in li["fa"]],
        "vb": [list(map(float, r)) for r in li["vb"]],
        "va": [list(map(float, r)) for r in li["va"]],
    }).with_columns(pl.lit(day).alias("date"), pl.lit(symbol).alias("symbol"))
    meta = {"date": day, "symbol": symbol, "d_max": li["d_max"],
            "n_gap_splits": fr["n_gap_splits"],
            "gap_s_removed": fr["gap_s_removed"],
            "n_dropped_session": fr["n_dropped_session"],
            "tradable_s": fr["tradable_s"],
            "n_marks": int(len(mk_ts)), "n_packets": int(len(pts)),
            "n_events": fr["n_events_total"], "n_trades": fr["n_trades_total"]}
    return marks, li_df, meta


# ------------------------------------------------------------------- cache

def vol_params(ent_win: str = ENT_WIN, lv_win_ns: int = LV_WIN_NS,
               g_win_ns: int = G_WIN_NS, horizons=HORIZONS_S,
               delta_cap: int = DELTA_MAX_CAP) -> str:
    payload = {"vol": VOL_VERSION, "grid": clocks.GRID_VERSION,
               "gap_s": clocks.GAP_SPLIT_S, "ent_w": ent_win,
               "lv_win_ns": lv_win_ns, "g_win_ns": g_win_ns,
               "horizons_s": list(horizons), "delta_cap": delta_cap,
               "lob_levels": LOB_LEVELS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def vol_dir(cfg: MMConfig, phash: str | None = None) -> Path:
    return cfg.cache / "vol" / (phash or vol_params())


def _write_day_cache(cfg: MMConfig, phash: str | None, day: str,
                     symbol: str, marks, li_df, meta: dict) -> None:
    d = vol_dir(cfg, phash)
    d.mkdir(parents=True, exist_ok=True)
    marks.write_parquet(d / f"{symbol}_{day}_marks.parquet")
    li_df.write_parquet(d / f"{symbol}_{day}_li.parquet")
    (d / f"{symbol}_{day}_meta.json").write_text(json.dumps(meta))


def ensure_lob20(cfg: MMConfig, day: str, symbols: list[str],
                 prev_day: str | None = None,
                 phash: str | None = None, verbose: bool = True) -> list[str]:
    """Build missing (symbol, day) caches from a 20-level LOB replay.

    Replays raw_events for ``day`` through ``qr book --levels 20`` into a
    temp root (env QR_VOL_LOB_ROOT, default <store>/../research/lob20_tmp;
    never into the main store's lob_snapshots/top_of_book/reports), builds
    li ingredients for the symbols missing from the cache, then deletes
    that day's temp output. Returns the list of symbols built.
    """
    d = vol_dir(cfg, phash)
    missing = [s for s in symbols
               if not (d / f"{s}_{day}_li.parquet").exists()]
    if not missing:
        return []
    lob_root = Path(os.environ.get("QR_VOL_LOB_ROOT")
                    or cfg.store.parent / "research" / "lob20_tmp")
    lob_root = lob_root.resolve()
    store = cfg.store.resolve()
    forbidden = (store / "lob_snapshots", store / "top_of_book",
                 store / "reports")
    for f in forbidden:
        if lob_root == f or f in lob_root.parents or lob_root in f.parents:
            raise ValueError(f"lob_root {lob_root} inside main store {f}")
    qr = cfg.qr_bin
    if not qr.exists():
        qr = cfg.repo / "dist" / "windows-x64" / "qr.exe"
    if not qr.exists():
        raise FileNotFoundError(f"qr binary: {qr}")
    raw_dir = store / "raw_events" / f"market={cfg.market}" / f"date={day}"
    if not raw_dir.exists():
        raise FileNotFoundError(raw_dir)
    cmd = [str(qr), "book", str(raw_dir), "--out", str(lob_root),
           "--levels", str(LOB_LEVELS), "--snapshot-ms", "1000"]
    t0 = time.time()
    subprocess.run(cmd, check=True)
    lob_file = (lob_root / "lob_snapshots" / f"market={cfg.market}"
                / f"date={day}" / "part-0.parquet")
    built = []
    try:
        for s in missing:
            marks, li_df, meta = build_day(
                cfg, day, s, prev_day=prev_day,
                lob_file=lob_file, lob_levels=LOB_LEVELS)
            _write_day_cache(cfg, phash, day, s, marks, li_df, meta)
            built.append(s)
            if verbose:
                print(f"[vol20] {s} {day}: d_max={meta['d_max']}, "
                      f"qr+build in {time.time()-t0:.1f}s")
    finally:
        for sub in ("lob_snapshots", "top_of_book", "reports"):
            dd = lob_root / sub / f"market={cfg.market}" / f"date={day}"
            if dd.exists():
                shutil.rmtree(dd)
    return built


def day_frames(cfg: MMConfig, day: str, symbol: str,
               prev_day: str | None = None, phash: str | None = None,
               verbose: bool = True):
    """Cached build of (marks, li, meta) for one symbol-day."""
    d = vol_dir(cfg, phash)
    pm = d / f"{symbol}_{day}_marks.parquet"
    pl_ = d / f"{symbol}_{day}_li.parquet"
    pj = d / f"{symbol}_{day}_meta.json"
    if pm.exists() and pl_.exists():
        meta = json.loads(pj.read_text()) if pj.exists() else {}
        return pl.read_parquet(pm), pl.read_parquet(pl_), meta
    t0 = time.time()
    marks, li_df, meta = build_day(cfg, day, symbol, prev_day)
    _write_day_cache(cfg, phash, day, symbol, marks, li_df, meta)
    if verbose:
        print(f"[vol] {symbol} {day}: {meta['n_events']} events, "
              f"{meta['n_packets']} packets, {meta['n_marks']} marks, "
              f"d_max={meta['d_max']} in {time.time()-t0:.1f}s")
    return marks, li_df, meta


# ------------------------------------------------------------------ targets

def decision_rows(marks: pl.DataFrame, h_s: int) -> pl.DataFrame:
    """Decision grid: row t = seg_start + j*H is the DECISION time (window
    start; features are taken at t), target RV_H = sum of r1^2 over
    (t, t+H] with the window fully inside the segment."""
    m = marks.sort("ts")
    ts = m["ts"].to_numpy(); sg = m["seg"].to_numpy()
    mid = m["mid"].to_numpy(); r1 = m["r1"].to_numpy()
    rows = []
    H = h_s * NS_PER_S
    start = np.flatnonzero(np.r_[True, np.diff(sg) != 0])
    end = np.r_[start[1:] - 1, len(sg) - 1] if len(start) else start
    cs_r2 = np.r_[0.0, np.cumsum(np.where(np.isfinite(r1), r1, 0.0) ** 2)]
    cs_nan = np.r_[0, np.cumsum(~np.isfinite(r1))]
    cs_mid_nan = np.r_[0, np.cumsum(~np.isfinite(mid))]
    for a, b in zip(start, end):
        t0 = ts[a]
        k = 1
        while t0 + k * H <= ts[b]:
            t_start, t_end = t0 + (k - 1) * H, t0 + k * H
            # r1 at mark m covers (m-1s, m]: window (t, t+H] wants marks > t
            i0 = np.searchsorted(ts, t_start, "right")
            i1 = np.searchsorted(ts, t_end, "right")
            rv = cs_r2[i1] - cs_r2[i0]
            n_nan = (cs_nan[i1] - cs_nan[i0]) + (cs_mid_nan[i1] - cs_mid_nan[i0])
            if n_nan == 0 and i1 - i0 > 0:
                j0 = np.searchsorted(ts, t_start, "right") - 1
                j1 = np.searchsorted(ts, t_end, "right") - 1
                r_h = (1e4 * np.log(mid[j1] / mid[j0])
                       if j0 >= a and mid[j0] > 0 and mid[j1] > 0 else np.nan)
                rows.append({"t": int(t_start), "seg": int(sg[a]),
                             "rv": float(rv), "r_h": float(r_h), "i0": int(i0)})
            k += 1
    return pl.DataFrame(rows) if rows else pl.DataFrame(
        schema={"t": pl.Int64, "seg": pl.Int64, "rv": pl.Float64,
                "r_h": pl.Float64, "i0": pl.Int64})


def feature_rows(marks: pl.DataFrame, li: pl.DataFrame | None,
                 h_s: int, delta: int | None = None,
                 g: float | None = None) -> pl.DataFrame:
    """Decision rows for one day: target + all model features at t.

    Columns: t, seg, rv, r_h, mid_t, ret_trail (log-mid over (t-H, t]),
    hour_msk, H120, Htc120, tc_age_s, lv_10, n_ev_10, dS10
    (Li NaN if li/delta/g missing).
    """
    d = decision_rows(marks, h_s)
    if d.is_empty():
        return d.with_columns([
            pl.lit(np.nan).alias(c) for c in
            ("mid_t", "ret_trail", "hour_msk", "H120", "Htc120", "tc_age_s",
             "vol_s", "tc_flat", "lv_10", "n_ev_10", "dS10")])
    ts = marks["ts"].to_numpy(); sg = marks["seg"].to_numpy()
    mid = marks["mid"].to_numpy()
    t = d["t"].to_numpy()
    i = np.searchsorted(ts, t, "right") - 1          # mark at t (window start)
    ok_i = (i >= 0) & (sg[np.clip(i, 0, None)] == d["seg"].to_numpy())
    i_p = np.searchsorted(ts, t - h_s * NS_PER_S, "right") - 1
    ok_p = (i_p >= 0) & (sg[np.clip(i_p, 0, None)] == d["seg"].to_numpy())
    mid_t = np.where(ok_i, mid[np.clip(i, 0, None)], np.nan)
    mid_p = np.where(ok_p, mid[np.clip(i_p, 0, None)], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ret_trail = np.where((mid_t > 0) & (mid_p > 0),
                             1e4 * np.log(mid_t / mid_p), np.nan)
    feat = lambda col: np.where(ok_i, marks[col].to_numpy()[np.clip(i, 0, None)], np.nan)
    dS10 = np.full(len(t), np.nan)
    if li is not None and delta is not None and g is not None:
        dS10 = np.where(ok_i, dS_at_marks(li, t, delta, g), np.nan)
    return d.with_columns(
        pl.Series("mid_t", mid_t), pl.Series("ret_trail", ret_trail),
        pl.Series("hour_msk", feat("hour_msk")),
        pl.Series("H120", feat("H120")), pl.Series("Htc120", feat("Htc120")),
        pl.Series("tc_age_s", feat("tc_age_s")),
        pl.Series("vol_s", feat("vol_s")),
        pl.Series("tc_flat", feat("tc_flat")),
        pl.Series("lv_10", feat("lv_10")),
        pl.Series("n_ev_10", feat("n_ev_10")), pl.Series("dS10", dS10))


# -------------------------------------------------------------- Li features

def packet_T(li: pl.DataFrame, delta: int, g: float) -> np.ndarray:
    """T_k = KE_k(delta) + g*(f_bid+f_ask)(delta) per packet (delta<=d_max)."""
    ke = np.stack(li["ke"].to_list())[:, delta - 1]
    fb = np.stack(li["fb"].to_list())[:, delta - 1]
    fa = np.stack(li["fa"].to_list())[:, delta - 1]
    return ke + g * (fb + fa)


def packet_dS(li: pl.DataFrame, delta: int, g: float) -> np.ndarray:
    """DeltaS_k = (T_k - T_{k-1})/T_k within a segment (NaN if T_k==0 or 1st)."""
    T = packet_T(li, delta, g)
    sg = li["seg"].to_numpy()
    same = np.diff(sg, prepend=sg[0] - 1) == 0
    dS = np.full(len(T), np.nan)
    ok = same & (T != 0)
    dS[ok] = (T[ok] - np.r_[T[0], T[:-1]][ok]) / T[ok]
    return dS


def mark_f(li: pl.DataFrame, marks_ts: np.ndarray, marks_seg: np.ndarray,
           delta: int) -> np.ndarray:
    """f_bid+f_ask of the last packet <= mark, same segment."""
    fb = np.stack(li["fb"].to_list())[:, delta - 1]
    fa = np.stack(li["fa"].to_list())[:, delta - 1]
    return asof_in_seg(li["ts"].to_numpy(), li["seg"].to_numpy(),
                       fb + fa, marks_ts, marks_seg)


def mark_aqv(li: pl.DataFrame, marks_ts: np.ndarray, marks_seg: np.ndarray,
             delta: int) -> np.ndarray:
    """AQV(delta) = V_bid + V_ask (eq.8) of the last packet <= mark."""
    vb = np.stack(li["vb"].to_list())[:, delta - 1]
    va = np.stack(li["va"].to_list())[:, delta - 1]
    return asof_in_seg(li["ts"].to_numpy(), li["seg"].to_numpy(),
                       vb + va, marks_ts, marks_seg)


def delta_corr_curve(marks_list: list[pl.DataFrame],
                     li_list: list[pl.DataFrame],
                     d_max: int) -> np.ndarray:
    """Pooled corr(dmid_1s, dAQV_1s) for delta = 1..d_max (paper Fig.1b)."""
    dm_parts, dV_parts = [], [[] for _ in range(d_max)]
    for marks, li in zip(marks_list, li_list):
        ts = marks["ts"].to_numpy(); sg = marks["seg"].to_numpy()
        mid = marks["mid"].to_numpy()
        same = np.diff(sg, prepend=sg[0] - 1) == 0
        dm = np.where(same, np.r_[np.nan, np.diff(mid)], np.nan)
        dm_parts.append(dm)
        for delta in range(1, d_max + 1):
            V = mark_aqv(li, ts, sg, delta)
            dV_parts[delta - 1].append(
                np.where(same, np.r_[np.nan, np.diff(V)], np.nan))
    dm = np.concatenate(dm_parts)
    out = np.full(d_max, np.nan)
    for delta in range(1, d_max + 1):
        dV = np.concatenate(dV_parts[delta - 1])
        ok = np.isfinite(dm) & np.isfinite(dV)
        if ok.sum() > 10 and np.std(dV[ok]) > 0:
            out[delta - 1] = np.corrcoef(dm[ok], dV[ok])[0, 1]
    return out


def fit_delta(marks_list: list[pl.DataFrame], li_list: list[pl.DataFrame],
              d_max: int) -> tuple[int, bool]:
    """Active depth per eqs. 5-7: smallest delta in 1..d_max with pooled
    corr(dmid_1s, dAQV_1s) <= 0 on 1s samples; d_max (flag True) if the
    sign never crosses."""
    curve = delta_corr_curve(marks_list, li_list, d_max)
    for delta in range(1, d_max + 1):
        c = curve[delta - 1]
        if np.isfinite(c) and c <= 0:
            return delta, False
    return d_max, True


def g_ratios(li: pl.DataFrame, delta: int) -> np.ndarray:
    """Per-60s-window sum(KE)/|Delta(f_bid - f_ask)| (adaptation of eq.16)."""
    ke = np.stack(li["ke"].to_list())[:, delta - 1]
    fb = np.stack(li["fb"].to_list())[:, delta - 1]
    fa = np.stack(li["fa"].to_list())[:, delta - 1]
    fdiff = fb - fa
    ts, sg = li["ts"].to_numpy(), li["seg"].to_numpy()
    start = np.flatnonzero(np.r_[True, np.diff(sg) != 0])
    end = np.r_[start[1:] - 1, len(sg) - 1] if len(start) else start
    vals = []
    for a, b in zip(start, end):
        tsb, fb_, fa_, ke_ = ts[a:b + 1], fdiff[a:b + 1], fa[a:b + 1], ke[a:b + 1]
        wid = (tsb - tsb[0]) // G_WIN_NS
        for w in np.unique(wid):
            m = wid == w
            den = abs(fb_[m][-1] - fb_[m][0])
            if den > 0:
                vals.append(ke_[m].sum() / den)
    return np.asarray(vals)


def fit_g(li_list: list[pl.DataFrame], delta: int) -> float:
    """g = median over all train-day 60s windows of g_ratios."""
    vals = np.concatenate([g_ratios(li, delta) for li in li_list]) \
        if li_list else np.empty(0)
    return float(np.median(vals)) if len(vals) else 1.0


def dS_at_marks(li: pl.DataFrame, marks_ts: np.ndarray,
                delta: int, g: float, win_ns: int = LV_WIN_NS) -> np.ndarray:
    """dS over trailing ``win_ns`` summed at each mark."""
    dS = packet_dS(li, delta, g)
    return trailing_sum(li["ts"].to_numpy(), dS, marks_ts, win_ns)


# ------------------------------------------------------------------- models

def qlike_star(y: np.ndarray, h: np.ndarray) -> np.ndarray:
    """QLIKE* = y/h + log h (defined at y=0; pairwise diffs = QLIKE diffs)."""
    return y / h + np.log(h)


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


def ewma_forecast(r_by_day: list[np.ndarray], lam: float,
                  init_var: float) -> list[np.ndarray]:
    """One-step EWMA variance forecasts per bar; reset to init each day.

    h_t = lam*h_{t-1} + (1-lam)*r_{t-1}^2, h_0 = init_var. Returns forecast
    for bar t (uses bars < t); NaN r values propagate h unchanged.
    """
    out = []
    for r in r_by_day:
        h = np.full(len(r), np.nan)
        hp = float(init_var)
        for t in range(len(r)):
            h[t] = hp
            if np.isfinite(r[t]):
                hp = lam * hp + (1 - lam) * r[t] ** 2
        out.append(h)
    return out


def _flat_days(r_by_day):
    """Concatenate day arrays with per-day lengths for the njit kernels."""
    lens = np.array([len(r) for r in r_by_day], np.int64)
    r = np.concatenate([np.asarray(x, float) for x in r_by_day]) \
        if len(lens) else np.empty(0)
    return r, lens


@njit(cache=True)
def _egarch_nll(w, b, a, g, r, lens):
    e_abs = np.sqrt(2 / np.pi)
    nll = 0.0
    pos = 0
    for d in range(len(lens)):
        lh = w / (1 - b) if abs(b) < 0.999 else 0.0
        lh = max(-50.0, min(50.0, lh))
        for _ in range(lens[d]):
            rt = r[pos]; pos += 1
            h = np.exp(lh)
            if np.isfinite(rt):
                nll += 0.5 * (lh + (rt * rt) / h)
                z = rt / np.exp(0.5 * lh)
                lh = w + b * lh + a * (abs(z) - e_abs) + g * z
            else:
                lh = w + b * lh + a * (0 - e_abs)
            lh = max(-50.0, min(50.0, lh))
    return nll


def _egarch_loglik(params, r, lens):
    """Negative Gaussian loglik of EGARCH(1,1) on day-reset recursion."""
    w, b, a, g = params
    if abs(b) >= 1 or a < 0:
        return np.inf
    return _egarch_nll(w, b, a, g, r, lens)


@njit(cache=True)
def _egarch_fc(w, b, a, g, r, lens):
    e_abs = np.sqrt(2 / np.pi)
    h = np.empty(len(r))
    pos = 0
    for d in range(len(lens)):
        lh = w / (1 - b) if abs(b) < 0.999 else 0.0
        lh = max(-50.0, min(50.0, lh))
        for _ in range(lens[d]):
            rt = r[pos]
            h[pos] = np.exp(lh)
            pos += 1
            if np.isfinite(rt):
                z = rt / np.exp(0.5 * lh)
                lh = w + b * lh + a * (abs(z) - e_abs) + g * z
            else:
                lh = w + b * lh + a * (0 - e_abs)
            lh = max(-50.0, min(50.0, lh))
    return h


def egarch_fit(r_by_day: list[np.ndarray], n_starts: int = 8,
               seed: int = 0) -> dict:
    """Gaussian MLE for EGARCH(1,1) with multistart (scipy L-BFGS-B)."""
    from scipy.optimize import minimize

    rng = np.random.default_rng(seed)
    bounds = [(-10, 10), (0, 0.999), (0, 2), (-1, 1)]
    rv0 = np.nanvar(np.concatenate(r_by_day)) if r_by_day else 1.0
    lv0 = np.log(rv0) if np.isfinite(rv0) and rv0 > 0 else 0.0
    starts = [np.array([-0.5, 0.9, 0.1, 0.0]),
              np.array([-1.0, 0.95, 0.05, 0.05]),
              np.array([-0.1, 0.8, 0.2, -0.05]),
              np.array([(1 - 0.9) * lv0, 0.9, 0.1, 0.0])]
    while len(starts) < n_starts:
        starts.append(np.array([rng.uniform(-3, 0), rng.uniform(0.5, 0.98),
                                rng.uniform(0.02, 0.4), rng.uniform(-0.3, 0.3)]))
    r, lens = _flat_days(r_by_day)
    best, res = np.inf, None
    for s in starts[:n_starts]:
        r_ = minimize(_egarch_loglik, s, args=(r, lens), method="L-BFGS-B",
                      bounds=bounds)
        if r_.fun < best:
            best, res = r_.fun, r_
    w, b, a, g = res.x
    return {"omega": float(w), "beta": float(b), "alpha": float(a),
            "gamma": float(g), "loglik": float(-best),
            "persistence": float(b)}


def egarch_forecast(params: dict, r_by_day: list[np.ndarray]) -> list[np.ndarray]:
    """One-step variance forecasts, recursion reset to unconditional each day."""
    w, b, a, g = params["omega"], params["beta"], params["alpha"], params["gamma"]
    r, lens = _flat_days(r_by_day)
    h = _egarch_fc(w, b, a, g, r, lens)
    out, pos = [], 0
    for n in lens:
        out.append(h[pos:pos + n]); pos += n
    return out


def variance_scale(r_by_day: list[np.ndarray],
                   y_by_day: list[np.ndarray]) -> float:
    """c = mean(RV_H)/mean(r_H^2) on aligned decision rows; the EWMA/EGARCH
    variance forecast is reported as c*h of RV_H."""
    r = np.concatenate(r_by_day); y = np.concatenate(y_by_day)
    m = np.isfinite(r) & np.isfinite(y)
    mr = np.mean(r[m] ** 2) if m.any() else np.nan
    if not np.isfinite(mr) or mr <= 0:
        return 1.0
    return float(np.mean(y[m]) / mr)


def ewma_fit_lambda(r_by_day: list[np.ndarray], y_by_day: list[np.ndarray],
                    lambdas=EWMA_LAMBDAS, init_var: float | None = None,
                    scale: float = 1.0) -> float:
    """Choose lambda minimizing train mean QLIKE* of RV vs scaled EWMA var."""
    flat = np.concatenate([r[np.isfinite(r)] for r in r_by_day]) \
        if r_by_day else np.array([1.0])
    init = float(np.nanvar(flat))
    init = init if np.isfinite(init) and init > 0 else 1.0
    best_l, best_q = lambdas[0], np.inf
    for lam in lambdas:
        h = [f * scale for f in ewma_forecast(r_by_day, lam, init)]
        y = np.concatenate(y_by_day); hh = np.concatenate(h)
        m = np.isfinite(y) & np.isfinite(hh) & (hh > 0)
        q = qlike_star(y[m], hh[m]).mean() if m.any() else np.inf
        if q < best_q:
            best_l, best_q = lam, q
    return float(best_l)


# ------------------------------------------------------------------- scoring

def _stack(dfs: list[pl.DataFrame], col: str) -> np.ndarray:
    return np.concatenate([d[col].to_numpy() for d in dfs]) \
        if dfs else np.empty(0)


def _bucket_means(x_tr: np.ndarray, y_tr: np.ndarray,
                  edges: np.ndarray) -> np.ndarray:
    """Train-mean y per bucket defined by ``edges`` (NaN -> nan)."""
    b = np.searchsorted(edges, x_tr)
    m = np.isfinite(x_tr) & np.isfinite(y_tr)
    means = np.full(len(edges) + 1, np.nan)
    for k in range(len(means)):
        sel = m & (b == k)
        if sel.any():
            means[k] = y_tr[sel].mean()
    return means


def fit_models(train: list[pl.DataFrame], test: list[pl.DataFrame],
               n_starts: int = 8, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Fit all models on train decision rows, forecast test rows.

    Returns (predictions DataFrame [model,date,t,h], params dict). h is NaN
    where a model is undefined on the row (missing feature) -- callers
    intersect. Models: NULL, EWMA, EGARCH, SINGHA1S_Q, SINGHA1S_FLAG,
    SINGHATC_Q, SINGHATC_FLAG, LI_OLS, LI_Q.
    """
    r_tr = [d["r_h"].to_numpy() for d in train]
    y_tr = [d["rv"].to_numpy() for d in train]
    H_tr = _stack(train, "H120"); C_tr = _stack(train, "Htc120")
    S_tr = _stack(train, "dS10")
    r_te = [d["r_h"].to_numpy() for d in test]
    y_te = [d["rv"].to_numpy() for d in test]
    H_te = [d["H120"].to_numpy() for d in test]
    C_te = [d["Htc120"].to_numpy() for d in test]
    S_te = [d["dS10"].to_numpy() for d in test]

    ycat = np.concatenate(y_tr) if y_tr else np.array([0.0])
    mean_rv = float(np.nanmean(ycat))
    c = variance_scale(r_tr, y_tr)
    init_var = float(np.nanmean(np.concatenate(r_tr) ** 2)) \
        if len(r_tr) else mean_rv
    if not np.isfinite(init_var) or init_var <= 0:
        init_var = mean_rv / c if c > 0 else mean_rv

    qs = np.array([0.05, 0.2, 0.4, 0.6, 0.8])
    ytr = np.concatenate(y_tr)
    Hq = np.quantile(H_tr[np.isfinite(H_tr)], qs) \
        if np.isfinite(H_tr).sum() > 10 else np.array([])
    Cq = np.quantile(C_tr[np.isfinite(C_tr)], qs) \
        if np.isfinite(C_tr).sum() > 10 else np.array([])
    Sq = np.quantile(S_tr[np.isfinite(S_tr)], qs) \
        if np.isfinite(S_tr).sum() > 10 else np.array([])
    Hb = _bucket_means(H_tr, ytr, Hq); Hb2 = _bucket_means(H_tr, ytr, Hq[:1])
    Cb = _bucket_means(C_tr, ytr, Cq); Cb2 = _bucket_means(C_tr, ytr, Cq[:1])
    Sb = _bucket_means(S_tr, ytr, Sq)
    # Li OLS: rv = a + b*dS
    mo = np.isfinite(S_tr) & np.isfinite(np.concatenate(y_tr))
    if mo.sum() > 3 and np.std(S_tr[mo]) > 0:
        b_ols, a_ols = np.polyfit(S_tr[mo], np.concatenate(y_tr)[mo], 1)
    else:
        b_ols, a_ols = 0.0, mean_rv
    floor_li = 0.01 * mean_rv

    lam = ewma_fit_lambda(r_tr, y_tr, scale=c)
    eg = egarch_fit(r_tr, n_starts=n_starts, seed=seed)
    h_ewma = ewma_forecast(r_te, lam, init_var)
    h_eg = egarch_forecast(eg, r_te)

    rows = []
    for di, d in enumerate(test):
        n = len(d)
        t = d["t"].to_numpy(); date = d["date"][0] if "date" in d.columns else di
        cand = {
            "NULL": np.full(n, mean_rv),
            "EWMA": h_ewma[di] * c,
            "EGARCH": h_eg[di] * c,
            "SINGHA1S_Q": np.where(np.isfinite(H_te[di]),
                                   Hb[np.searchsorted(Hq, H_te[di])], np.nan),
            "SINGHA1S_FLAG": np.where(np.isfinite(H_te[di]),
                                      Hb2[np.searchsorted(Hq[:1], H_te[di])], np.nan),
            "SINGHATC_Q": np.where(np.isfinite(C_te[di]),
                                   Cb[np.searchsorted(Cq, C_te[di])], np.nan),
            "SINGHATC_FLAG": np.where(np.isfinite(C_te[di]),
                                      Cb2[np.searchsorted(Cq[:1], C_te[di])], np.nan),
            "LI_OLS": np.where(np.isfinite(S_te[di]),
                               np.maximum(a_ols + b_ols * S_te[di], floor_li), np.nan),
            "LI_Q": np.where(np.isfinite(S_te[di]),
                             Sb[np.searchsorted(Sq, S_te[di])], np.nan),
        }
        for model, h in cand.items():
            rows.append(pd.DataFrame({"model": model, "date": date,
                                      "t": t, "h": h}))
    preds = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["model", "date", "t", "h"])
    params = {"mean_rv": mean_rv, "c": c, "lambda": lam, "egarch": eg,
              "Hq": Hq, "Cq": Cq, "Sq": Sq, "H_buckets": Hb,
              "C_buckets": Cb, "S_buckets": Sb,
              "ols_a": float(a_ols), "ols_b": float(b_ols),
              "li_floor": floor_li}
    return preds, params


def _egarch_z(params: dict, r_by_day: list[np.ndarray]) -> np.ndarray:
    """Standardized residuals z_t = r_t / sqrt(h_t) of a fitted EGARCH."""
    h = egarch_forecast(params, r_by_day)
    r = np.concatenate(r_by_day); hh = np.concatenate(h)
    m = np.isfinite(r) & (hh > 0)
    z = np.full(len(r), np.nan)
    z[m] = r[m] / np.sqrt(hh[m])
    return z


def mz_ols(y: np.ndarray, h: np.ndarray) -> dict:
    """Mincer-Zarnowitz: y = a + b h."""
    m = np.isfinite(y) & np.isfinite(h)
    if m.sum() < 3 or np.std(h[m]) == 0:
        return {"mz_a": np.nan, "mz_b": np.nan, "mz_r2": np.nan}
    b, a = np.polyfit(h[m], y[m], 1)
    r = np.corrcoef(y[m], h[m])[0, 1]
    return {"mz_a": float(a), "mz_b": float(b), "mz_r2": float(r ** 2)}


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
