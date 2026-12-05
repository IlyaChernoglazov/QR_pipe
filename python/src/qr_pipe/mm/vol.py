"""Volatility forecasting on the trade clock: two methods + an EGARCH-X
bridge, one protocol.

Common target for every model: realized variance over the next N_TRADES
aggressive orders, RV_n(i) = sum of squared per-trade log-mid returns
r_j^2 for j = i+1..i+n, at decision rows = last trade of each packet
inside tradable segments. All clocks are trade clocks:

  - SINGHA (arXiv 2512.15720): 15-state Markov transition entropy on the
    trade sequence (sign of mid change x volume quintile over trailing
    ENT_W trades). Used (a) as reference bucket models SINGHA_Q /
    SINGHA_FLAG and (b) as the exogenous driver of EGARCH-X.
  - VERTOX ("Volatility forecasting from HFT"): EWMA and EGARCH(1,1) on
    per-trade returns, scaled to RV_n by a train-fitted constant c.
  - EGARCH-X bridge: EGARCH(1,1) with an exogenous shift term
    theta * x_t in the log-variance recursion, where x is the (lagged,
    train-standardized) trade entropy -- raw H for EGARCH_H, H
    residualized on [flat_share, trade intensity] for EGARCH_HRES,
    non-flat entropy Hnz for EGARCH_HNZ, or both H and Hnz jointly
    (theta vector) for EGARCH_H2.

Hnz is the SAME Singha chain computed on the subsequence of trades with
r != 0 (flat trades removed): states = sign of mid change x volume
quintile over the trailing w non-flat trades, mapped back to all trades
by forward-fill (each trade carries the Hnz of the latest completed
non-flat window). This restores the paper's "ordered/hidden order flow"
setting where low entropy means directional, not inactive, flow.

Sample: only universe-manifest symbol-days; the store's day file holds the
previous evening session, so session_mask keeps packets/events whose MSK
calendar date is D or prev(D) (largest store partition < D). Segments =
tradable segments split at >GAP_SPLIT_S pauses, exactly as clocks.py v7.

The per-day cache stores the trade frame only (one row per aggressive
order, with mid/r/H/flat120/tint columns); no other grids are kept.

Exogeneity / causality convention
---------------------------------
x_by_day passed to egarch_fit / egarch_forecast / egarch_forecast_n must
be aligned with r_by_day, and x[t] must be known BEFORE r[t] is
realized. fit_models builds x by lagging the raw per-trade series by one
trade inside each day (H_t contains the sign of r_t itself, so the raw
value is not pre-trade information). The kernels then literally use
x_t as the time-t conditioning term:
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
import json
import os
import time
from datetime import date as _date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from numba import njit

from . import clocks, data, regimes
from .config import MMConfig
from .tape import TRADE

NS_PER_S = clocks.NS_PER_S
MSK_OFFSET_NS = clocks.MSK_OFFSET_NS
DAY_NS = clocks.DAY_NS

VOL_VERSION = "v9"  # v9: + Hnz (non-flat transition entropy) channel
N_TRADES = int(os.environ.get("QR_VOL_N_TRADES", "50"))  # horizon, trades
ENT_W = int(os.environ.get("QR_VOL_ENT_W", "120"))  # entropy window, trades
EWMA_LAMBDAS = tuple(np.round(np.arange(0.80, 0.996, 0.005), 3))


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
    > GAP_SPLIT_S holes.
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


def trades_frame(fr: dict) -> pl.DataFrame:
    """One row per aggressive order = one trade.

    Raw tape: each trade_id has exactly 2 legs; the first (seq order) is
    the aggressor and carries its order_id across all its fills. A trade
    groups the aggressor's first legs by order_id (never spans packets):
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
    _, first_pos = np.unique(tid, return_index=True)
    first = idx[first_pos]                    # aggressor legs, seq order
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


def trade_entropy(tr_mid: np.ndarray, tr_vol: np.ndarray,
                  tr_ts: np.ndarray, tr_seg: np.ndarray,
                  w: int = 120, min_transitions: int = 60,
                  min_volume_obs: int = 5) -> np.ndarray:
    """Singha entropy on the trade clock: state = sign(mid_j - mid_{j-1})
    x quintile of vol_j among the trailing ``w`` trades; transition window
    ``w`` rows, reset per segment. Returns H aligned to trades."""
    H = np.full(len(tr_ts), np.nan)
    bnd = np.flatnonzero(np.r_[True, np.diff(tr_seg) != 0])
    bnd = np.r_[bnd, len(tr_ts)]
    for a, b in zip(bnd[:-1], bnd[1:]):
        if b - a < 2:
            continue
        idx = pd.DatetimeIndex(tr_ts[a:b])
        h = regimes.markov_transition_entropy(
            pd.Series(tr_mid[a:b], index=idx),
            volume=pd.Series(np.asarray(tr_vol[a:b], float), index=idx),
            window=w, volume_window=w,
            min_transitions=min_transitions,
            min_volume_obs=min_volume_obs)
        H[a:b] = h.to_numpy()
    return H


def trade_entropy_nz(tr_mid: np.ndarray, tr_vol: np.ndarray,
                     tr_ts: np.ndarray, tr_seg: np.ndarray,
                     tr_r: np.ndarray, w: int = 120,
                     min_transitions: int = 60,
                     min_volume_obs: int = 5) -> np.ndarray:
    """Non-flat Singha entropy: the same sign x volume-quintile chain as
    ``trade_entropy`` but computed on the subsequence of trades with
    ``r != 0`` (r in bp; exact zeros are the flat state), per segment.

    Because consecutive flats share the same mid, the sign of each kept
    mid diff equals the sign of the trade's own r, so states are purely
    +/- directional. The resulting per-non-flat-trade series is mapped
    back to ALL trades in the segment by asof/forward-fill: every trade
    carries the Hnz of the latest completed non-flat window ending at or
    before it (NaN before the first window completes). Causal only --
    no future data; windows count non-flat trades, not clock positions.
    """
    tr_r = np.asarray(tr_r, float)
    H = np.full(len(tr_ts), np.nan)
    bnd = np.flatnonzero(np.r_[True, np.diff(tr_seg) != 0])
    bnd = np.r_[bnd, len(tr_ts)]
    for a, b in zip(bnd[:-1], bnd[1:]):
        r = tr_r[a:b]
        nz = np.flatnonzero(np.isfinite(r) & (r != 0.0))
        if len(nz) < 2:
            continue
        nz_ts = tr_ts[a:b][nz]
        idx = pd.DatetimeIndex(nz_ts)
        h = regimes.markov_transition_entropy(
            pd.Series(tr_mid[a:b][nz], index=idx),
            volume=pd.Series(np.asarray(tr_vol[a:b][nz], float), index=idx),
            window=w, volume_window=w,
            min_transitions=min_transitions,
            min_volume_obs=min_volume_obs).to_numpy()
        pos = np.searchsorted(nz_ts, tr_ts[a:b], "right") - 1
        out = np.full(b - a, np.nan)
        hit = pos >= 0
        out[hit] = h[pos[hit]]
        H[a:b] = out
    return H


def flat_share(r: np.ndarray, seg: np.ndarray, w: int = 120) -> np.ndarray:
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
                    w: int = ENT_W) -> np.ndarray:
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
              prev_day: str | None = None):
    """Build the cached (trades, meta) pair for one symbol-day.

    trades = per-aggressive-order clock with mid/r plus the per-trade
    features H (Singha entropy), Hnz (non-flat entropy), flat120 (share
    of flat returns) and tint (trailing trade intensity) used by the
    EGARCH-X models.
    """
    fr = packet_frame(cfg, day, symbol, prev_day)

    tr = trades_frame(fr)
    if tr.height:
        H = trade_entropy(tr["mid"].to_numpy(), tr["vol"].to_numpy(),
                          tr["ts"].to_numpy(), tr["seg"].to_numpy(),
                          w=ENT_W)
        hnz = trade_entropy_nz(tr["mid"].to_numpy(), tr["vol"].to_numpy(),
                               tr["ts"].to_numpy(), tr["seg"].to_numpy(),
                               tr["r"].to_numpy(), w=ENT_W)
        fs = flat_share(tr["r"].to_numpy(), tr["seg"].to_numpy(), w=ENT_W)
        ti = trade_intensity(tr["ts"].to_numpy(), tr["seg"].to_numpy())
        tr = tr.with_columns(pl.Series("H", H), pl.Series("Hnz", hnz),
                             pl.Series("flat120", fs),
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

def vol_params(ent_w: int = ENT_W, n_trades: int = N_TRADES) -> str:
    payload = {"vol": VOL_VERSION, "grid": clocks.GRID_VERSION,
               "gap_s": clocks.GAP_SPLIT_S, "ent_w": ent_w,
               "n_trades": n_trades}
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
               verbose: bool = True):
    """Cached build of (trades, meta) for one symbol-day."""
    d = vol_dir(cfg, phash)
    pt = d / f"{symbol}_{day}_trades.parquet"
    pj = d / f"{symbol}_{day}_meta.json"
    if pt.exists():
        meta = json.loads(pj.read_text()) if pj.exists() else {}
        return pl.read_parquet(pt), meta
    t0 = time.time()
    tr, meta = build_day(cfg, day, symbol, prev_day)
    _write_day_cache(cfg, phash, day, symbol, tr, meta)
    if verbose:
        print(f"[vol] {symbol} {day}: {meta['n_events']} events, "
              f"{meta['n_packets']} packets, {meta['n_trades']} trades "
              f"in {time.time()-t0:.1f}s")
    return tr, meta


# ------------------------------------------------------------------ targets

def feature_rows(tr: pl.DataFrame, n: int = N_TRADES) -> pl.DataFrame:
    """Decision rows on the trade clock: one row per LAST trade of each
    packet. Target RV_n(i) = sum r_j^2 over trades i+1..i+n inside the
    segment (row dropped if the window crosses a segment or hits NaN r);
    r_h = signed sum over the same window; dur_s = ts_{i+n} - ts_i.
    Features at i (ts <= ts_i): H, flat120, tint, ret_trail = log mid over
    the last n trades, mid_t, hour_msk.
    """
    schema = {"t": pl.Int64, "seg": pl.Int64, "i": pl.Int64,
              "rv": pl.Float64, "r_h": pl.Float64, "dur_s": pl.Float64,
              "ret_trail": pl.Float64, "mid_t": pl.Float64,
              "hour_msk": pl.Int64, "H": pl.Float64, "Hnz": pl.Float64,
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
    out = pl.DataFrame({
        "t": ts[dec], "seg": sg[dec], "i": dec.astype(np.int64),
        "rv": rv, "r_h": rh, "dur_s": dur,
        "ret_trail": ret_trail, "mid_t": mid_t,
        "hour_msk": ((ts[dec] + MSK_OFFSET_NS) // (3600 * NS_PER_S)) % 24})
    if "H" in tr.columns:
        out = out.with_columns(pl.Series("H", tr["H"].to_numpy()[dec]))
    if "Hnz" in tr.columns:
        out = out.with_columns(pl.Series("Hnz", tr["Hnz"].to_numpy()[dec]))
    if "flat120" in tr.columns:
        out = out.with_columns(
            pl.Series("flat120", tr["flat120"].to_numpy()[dec]))
    if "tint" in tr.columns:
        out = out.with_columns(
            pl.Series("tint", tr["tint"].to_numpy()[dec]))
    return out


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
              n: int = N_TRADES) -> list[np.ndarray]:
    """EWMA n-trade variance forecast: n * h_{i+1} (h after observing r_i)."""
    out = []
    for h in ewma_forecast(r_by_day, lam, init_var):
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
                      n: int = N_TRADES) -> list[np.ndarray]:
    """n-trade-ahead variance sum forecasts, day-reset recursion."""
    w, b, a, g = (params["omega"], params["beta"], params["alpha"],
                  params["gamma"])
    r, lens = _flat_days(r_by_day)
    X = _flat_x(x_by_day, lens)
    th = _theta_vec(params, X.shape[1]) if X.shape[1] else np.zeros(0)
    fc = _egarch_fc_n(w, b, a, g, th, r, X, lens, n)
    out, pos = [], 0
    for n_ in lens:
        out.append(fc[pos:pos + n_]); pos += n_
    return out


def model_input(rows: pl.DataFrame, tr: pl.DataFrame) -> dict:
    """fit_models input for one day: decision rows + full trade sequence.

    Keys: rows (decision frame), r (per-trade returns), i (trade index of
    each row), H / Hnz / flat / int (per-trade exog series aligned with
    r -- raw, NOT lagged; fit_models applies the causality lag itself)."""
    m = tr.height
    return {"rows": rows,
            "r": np.asarray(tr["r"], float),
            "i": rows["i"].to_numpy().astype(np.int64),
            "H": np.asarray(tr["H"], float) if "H" in tr.columns
            else np.full(m, np.nan),
            "Hnz": np.asarray(tr["Hnz"], float) if "Hnz" in tr.columns
            else np.full(m, np.nan),
            "flat": np.asarray(tr["flat120"], float) if "flat120" in tr.columns
            else np.full(m, np.nan),
            "int": np.asarray(tr["tint"], float) if "tint" in tr.columns
            else np.full(m, np.nan)}


# ------------------------------------------------------------------- scoring

def _stack_rows(days: list[dict], col: str) -> np.ndarray:
    return np.concatenate([d["rows"][col].to_numpy() for d in days]) \
        if days else np.empty(0)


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


def _lag1(a: np.ndarray) -> np.ndarray:
    """Shift a per-trade series one trade later within the day: out[t] =
    a[t-1] (out[0] = NaN), so out[t] is known before r_t is realized."""
    a = np.asarray(a, float)
    out = np.full(len(a), np.nan)
    out[1:] = a[:-1]
    return out


def fit_models(train: list[dict], test: list[dict],
               n: int = N_TRADES, n_starts: int = 8,
               seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Fit all models on train days, forecast test decision rows.

    Each day is model_input(rows, trades): {"rows", "r", "i", "H", "Hnz",
    "flat", "int"} where r is the full per-trade return array, i the
    trade index of each row and H/Hnz/flat/int the per-trade exog series
    aligned with r. Returns (predictions DataFrame [model,date,t,h],
    params dict); h is NaN where a model is undefined on the row --
    callers intersect. Models: NULL, EWMA, EGARCH, EGARCH_H, EGARCH_HRES,
    EGARCH_HNZ, EGARCH_H2, SINGHA_Q, SINGHA_FLAG.

    EGARCH-X exog channels (see module docstring for the causality
    convention): x[t] = (raw[t-1] - mean) / std with mean/std from the
    TRAIN per-trade series; raw = H for EGARCH_H, residual of the train
    OLS H ~ 1 + flat120 + tint for EGARCH_HRES, and raw = Hnz (non-flat
    entropy) for EGARCH_HNZ. EGARCH_H2 uses both standardized channels
    jointly (theta vector over the (H, Hnz) x-matrix).
    """
    def cols(d, name):
        return [x["rows"][name].to_numpy() for x in d]

    def day_series(d, key):
        return np.asarray(d.get(key, np.full(len(d["r"]), np.nan)), float)

    r_tr = [d["r"] for d in train]; i_tr = [d["i"] for d in train]
    y_tr = cols(train, "rv")
    H_tr = _stack_rows(train, "H")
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
    ewma_te = ewma_fc_n(r_te, lam, init, n)
    eg_te = egarch_forecast_n(eg, r_te, n=n)

    # --- exog channels for EGARCH-X -------------------------------------
    def std_params(raw_by_day):
        v = np.concatenate([_lag1(a) for a in raw_by_day]) \
            if raw_by_day else np.empty(0)
        v = v[np.isfinite(v)]
        mu = float(v.mean()) if len(v) else 0.0
        sd = float(v.std()) if len(v) and v.std() > 0 else 1.0
        return {"mean": mu, "std": sd}

    def x_of(raw_by_day, sp):
        return [(_lag1(a) - sp["mean"]) / sp["std"] for a in raw_by_day]

    # HRES: residual of H on [1, flat120, tint], OLS on train trades only
    Hd = np.concatenate([day_series(d, "H") for d in train]) \
        if train else np.empty(0)
    Fd = np.concatenate([day_series(d, "flat") for d in train]) \
        if train else np.empty(0)
    Id = np.concatenate([day_series(d, "int") for d in train]) \
        if train else np.empty(0)
    mo = np.isfinite(Hd) & np.isfinite(Fd) & np.isfinite(Id)
    if mo.sum() > 3 and np.std(Hd[mo]) > 0:
        A = np.c_[np.ones(int(mo.sum())), Fd[mo], Id[mo]]
        coef, *_ = np.linalg.lstsq(A, Hd[mo], rcond=None)
    else:
        coef = np.array([float(np.nanmean(Hd)) if len(Hd) else 0.0,
                         0.0, 0.0])
    ortho = {"const": float(coef[0]), "b_flat": float(coef[1]),
             "b_int": float(coef[2])}

    def hres(d):
        return day_series(d, "H") - (coef[0] + coef[1] * day_series(d, "flat")
                                     + coef[2] * day_series(d, "int"))

    sp_H = std_params([day_series(d, "H") for d in train])
    sp_R = std_params([hres(d) for d in train])
    sp_N = std_params([day_series(d, "Hnz") for d in train])
    xH_tr = x_of([day_series(d, "H") for d in train], sp_H)
    xH_te = x_of([day_series(d, "H") for d in test], sp_H)
    xR_tr = x_of([hres(d) for d in train], sp_R)
    xR_te = x_of([hres(d) for d in test], sp_R)
    xN_tr = x_of([day_series(d, "Hnz") for d in train], sp_N)
    xN_te = x_of([day_series(d, "Hnz") for d in test], sp_N)
    xH2_tr = [np.column_stack([a, b]) for a, b in zip(xH_tr, xN_tr)]
    xH2_te = [np.column_stack([a, b]) for a, b in zip(xH_te, xN_te)]

    egH = egarch_fit(r_tr, x_by_day=xH_tr, n_starts=n_starts, seed=seed)
    egR = egarch_fit(r_tr, x_by_day=xR_tr, n_starts=n_starts, seed=seed)
    egN = egarch_fit(r_tr, x_by_day=xN_tr, n_starts=n_starts, seed=seed)
    eg2 = egarch_fit(r_tr, x_by_day=xH2_tr, n_starts=n_starts, seed=seed)
    raw_egH = at_rows(egarch_forecast_n(egH, r_tr, x_by_day=xH_tr, n=n), i_tr)
    mH = np.isfinite(raw_egH) & np.isfinite(ytr) & (raw_egH > 0)
    c_egH = float(np.mean(ytr[mH]) / np.mean(raw_egH[mH])) if mH.any() else 1.0
    raw_egR = at_rows(egarch_forecast_n(egR, r_tr, x_by_day=xR_tr, n=n), i_tr)
    mR = np.isfinite(raw_egR) & np.isfinite(ytr) & (raw_egR > 0)
    c_egR = float(np.mean(ytr[mR]) / np.mean(raw_egR[mR])) if mR.any() else 1.0
    raw_egN = at_rows(egarch_forecast_n(egN, r_tr, x_by_day=xN_tr, n=n), i_tr)
    mN = np.isfinite(raw_egN) & np.isfinite(ytr) & (raw_egN > 0)
    c_egN = float(np.mean(ytr[mN]) / np.mean(raw_egN[mN])) if mN.any() else 1.0
    raw_eg2 = at_rows(egarch_forecast_n(eg2, r_tr, x_by_day=xH2_tr, n=n), i_tr)
    m2 = np.isfinite(raw_eg2) & np.isfinite(ytr) & (raw_eg2 > 0)
    c_eg2 = float(np.mean(ytr[m2]) / np.mean(raw_eg2[m2])) if m2.any() else 1.0
    egH_te = egarch_forecast_n(egH, r_te, x_by_day=xH_te, n=n)
    egR_te = egarch_forecast_n(egR, r_te, x_by_day=xR_te, n=n)
    egN_te = egarch_forecast_n(egN, r_te, x_by_day=xN_te, n=n)
    eg2_te = egarch_forecast_n(eg2, r_te, x_by_day=xH2_te, n=n)
    theta_se = {"H": egarch_theta_se(egH, r_tr, xH_tr),
                "HRES": egarch_theta_se(egR, r_tr, xR_tr),
                "HNZ": egarch_theta_se(egN, r_tr, xN_tr),
                "H2": egarch_theta_se(eg2, r_tr, xH2_tr)}

    qs = np.array([0.05, 0.2, 0.4, 0.6, 0.8])
    Hq = np.quantile(H_tr[np.isfinite(H_tr)], qs) \
        if np.isfinite(H_tr).sum() > 10 else np.array([])
    Hb = _bucket_means(H_tr, ytr, Hq); Hb2 = _bucket_means(H_tr, ytr, Hq[:1])

    rows = []
    for di, d in enumerate(test):
        rr = d["rows"]; nn = rr.height
        t = rr["t"].to_numpy()
        date = rr["date"][0] if "date" in rr.columns else di
        xHrow = rr["H"].to_numpy() if "H" in rr.columns else np.full(nn, np.nan)
        raw_e = ewma_te[di][i_te[di]]
        raw_g = eg_te[di][i_te[di]]
        raw_h = egH_te[di][i_te[di]]
        raw_r = egR_te[di][i_te[di]]
        raw_n = egN_te[di][i_te[di]]
        raw_2 = eg2_te[di][i_te[di]]
        cand = {
            "NULL": np.full(nn, mean_rv),
            "EWMA": np.where(np.isfinite(raw_e), c_ewma * raw_e, np.nan),
            "EGARCH": np.where(np.isfinite(raw_g), c_eg * raw_g, np.nan),
            "EGARCH_H": np.where(np.isfinite(raw_h), c_egH * raw_h, np.nan),
            "EGARCH_HRES": np.where(np.isfinite(raw_r), c_egR * raw_r, np.nan),
            "EGARCH_HNZ": np.where(np.isfinite(raw_n), c_egN * raw_n, np.nan),
            "EGARCH_H2": np.where(np.isfinite(raw_2), c_eg2 * raw_2, np.nan),
            "SINGHA_Q": np.where(np.isfinite(xHrow),
                                 Hb[np.searchsorted(Hq, xHrow)], np.nan),
            "SINGHA_FLAG": np.where(np.isfinite(xHrow),
                                    Hb2[np.searchsorted(Hq[:1], xHrow)], np.nan),
        }
        for model, h in cand.items():
            rows.append(pd.DataFrame({"model": model, "date": date,
                                      "t": t, "h": h}))
    preds = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["model", "date", "t", "h"])
    params = {"mean_rv": mean_rv, "c_ewma": c_ewma, "c_eg": c_eg,
              "c_egH": c_egH, "c_egHRES": c_egR,
              "c_egHNZ": c_egN, "c_egH2": c_eg2,
              "lambda": lam, "egarch": eg, "egarch_h": egH,
              "egarch_hres": egR, "egarch_hnz": egN, "egarch_h2": eg2,
              "theta_se": theta_se,
              "init_var": init, "Hq": Hq, "H_buckets": Hb,
              "x_H": sp_H, "x_HRES": sp_R, "x_HNZ": sp_N, "ortho": ortho}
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
