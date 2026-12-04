"""Volatility forecasting on the trade clock: three methods, one protocol.

Common target for every model: realized variance over the next N_TRADES
aggressive orders, RV_n(i) = sum of squared per-trade log-mid returns
r_j^2 for j = i+1..i+n, at decision rows = last trade of each packet
inside tradable segments. All clocks are trade clocks:

  - SINGHA (arXiv 2512.15720): 15-state Markov transition entropy on the
    trade sequence (sign of mid change x volume quintile over trailing
    ENT_W trades).
  - LI (Entropy 2024, 26, 24): thermodynamic temperature / entropy
    production in event clock; delta and g fitted per fold on 1s-snapshot
    calibration exactly as the paper (fit_delta / fit_g), dS/LV then
    aggregated over the last n trades' packets.
  - VERTOX ("Volatility forecasting from HFT"): EWMA and EGARCH(1,1) on
    per-trade returns, scaled to RV_n by a train-fitted constant c.

Sample: only universe-manifest symbol-days; the store's day file holds the
previous evening session, so session_mask keeps packets/events whose MSK
calendar date is D or prev(D) (largest store partition < D). Segments =
tradable segments split at >GAP_SPLIT_S pauses, exactly as clocks.py v7.

The per-day cache stores (a) a slim 1-second mark frame used ONLY for the
delta calibration curve, (b) a per-packet Li frame with KE/PE/AQV
ingredients for every candidate depth delta in 1..D_max, and (c) the
trade frame (one row per aggressive order).
"""
from __future__ import annotations

import hashlib
import json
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

VOL_VERSION = "v7"  # v7: Li ingredients from Rust li_packets (qr book --li-levels)
N_TRADES = 50                     # forecast horizon in trades
ENT_W = 120                       # Singha transition/volume window (trades)
G_WIN_NS = 60 * NS_PER_S          # g calibration window
EWMA_LAMBDAS = tuple(np.round(np.arange(0.80, 0.996, 0.005), 3))
DELTA_MAX_CAP = 100               # hard bound on candidate depth in ticks
LI_LEVELS = 100                   # li_packets depth (scripts/build_li.py)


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


def li_packets_path(cfg: MMConfig, day: str,
                    levels: int = LI_LEVELS) -> Path:
    """Per-packet Li ingredients parquet for one day (built by
    ``qr book --li-levels`` via scripts/build_li.py)."""
    return (cfg.store / "li_packets" / f"levels={levels}"
            / f"market={cfg.market}" / f"date={day}" / "part-0.parquet")


def li_ingredients(fr: dict, cfg: MMConfig, day: str, symbol: str,
                   li_file: Path | None = None,
                   levels: int = LI_LEVELS) -> dict:
    """Per-packet Li ingredients for every candidate delta 1..D.

    Reads the Rust-exported li_packets file (flat ke_/fb_/fa_/vb_/va_ i
    columns per packet, all in ticks) and aligns it to the session-filtered
    packet grid by ts. d_max = min(per-packet tick coverage, DELTA_MAX_CAP,
    levels) over the day's packets.
    """
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    ts, seg = fr["ts"], fr["seg"]
    n = len(ts)
    if n == 0:
        return {"ts": ts, "seg": seg, "mid_ticks": np.empty(0),
                "dmid_ticks": np.empty(0), "cov": np.empty(0, np.int64),
                "ke": np.empty((0, 0)), "fb": np.empty((0, 0)),
                "fa": np.empty((0, 0)), "vb": np.empty((0, 0)),
                "va": np.empty((0, 0)),
                "cum_trades": np.empty(0, np.int64),
                "cum_trvol": np.empty(0, np.int64), "d_max": 0}
    prev_same = np.diff(seg, prepend=seg[0] - 1) == 0

    if li_file is None:
        li_file = li_packets_path(cfg, day, levels)
    if not li_file.exists():
        raise FileNotFoundError(
            f"li packets missing: {li_file}\n"
            f"build it first: python/.venv/Scripts/python.exe "
            f"scripts/build_li.py --dates {day} "
            f"--symbols {symbol} --levels {levels}")
    table = ds.dataset(str(li_file), format="parquet").to_table(
        columns=["ts_ns", "cov"], filter=pc.field("symbol") == symbol)
    if table.num_rows == 0:
        raise ValueError(
            f"symbol {symbol} not in {li_file}; rebuild with "
            f"scripts/build_li.py --symbols including {symbol}")
    li_ts = table["ts_ns"].to_numpy().astype("datetime64[ns]").astype(np.int64)
    cov_file = table["cov"].to_numpy().astype(np.int64)
    order = np.argsort(li_ts, kind="stable")
    li_ts, cov_file = li_ts[order], cov_file[order]
    pos = np.searchsorted(li_ts, ts, "left")
    ok = (pos < len(li_ts)) & (li_ts[np.clip(pos, 0, None)] == ts)
    if not ok.all():
        raise ValueError(
            f"{int((~ok).sum())} packet ts of {symbol} {day} missing in "
            f"{li_file}: packet grid mismatch")
    sel = order[pos]                      # file-row index per packet
    cov = cov_file[pos]
    d_max = int(max(1, min(DELTA_MAX_CAP, levels,
                           int(cov.min()) if n else 1)))

    cols = [f"{p}_{i}" for p in ("ke", "fb", "fa", "vb", "va")
            for i in range(1, d_max + 1)]
    table = ds.dataset(str(li_file), format="parquet").to_table(
        columns=cols, filter=pc.field("symbol") == symbol)

    def arr(prefix: str) -> np.ndarray:
        return np.stack([table[f"{prefix}_{i}"].to_numpy()
                         for i in range(1, d_max + 1)], axis=1)[sel]

    dmid = np.where(prev_same, np.r_[np.nan, np.diff(fr["mid"])], np.nan)
    return {"ts": ts, "seg": seg, "mid_ticks": fr["mid"].copy(),
            "dmid_ticks": dmid, "cov": cov.astype(np.int64),
            "ke": arr("ke"), "fb": arr("fb"), "fa": arr("fa"),
            "vb": arr("vb"), "va": arr("va"),
            "cum_trades": fr["cum_trades"], "cum_trvol": fr["cum_trvol"],
            "d_max": d_max}


def build_day(cfg: MMConfig, day: str, symbol: str,
              prev_day: str | None = None):
    """Build the cached (marks, li, trades) frames for one symbol-day.

    marks = 1-second grid (ts, seg, mid) used ONLY for delta calibration
    (paper eq.7); trades = per-aggressive-order clock with mid/r/H/flat;
    li = per-packet thermodynamic ingredients for delta = 1..d_max.
    """
    fr = packet_frame(cfg, day, symbol, prev_day)
    ts, seg, valid = fr["ts"], fr["seg"], fr["valid"]

    mk_ts, mk_seg = mark_grid(ts, seg, valid)
    mid_m = asof_in_seg(ts[valid], seg[valid], fr["mid_px"][valid],
                        mk_ts, mk_seg)
    marks = pl.DataFrame({"ts": mk_ts, "seg": mk_seg, "mid": mid_m})

    tr = trades_frame(fr)
    if tr.height:
        H = trade_entropy(tr["mid"].to_numpy(), tr["vol"].to_numpy(),
                          tr["ts"].to_numpy(), tr["seg"].to_numpy(),
                          w=ENT_W)
        fs = flat_share(tr["r"].to_numpy(), tr["seg"].to_numpy(), w=ENT_W)
        tr = tr.with_columns(pl.Series("H", H), pl.Series("flat120", fs))

    li = li_ingredients(fr, cfg, day, symbol)
    pts = li["ts"]
    li_df = pl.DataFrame({
        "ts": pts, "seg": li["seg"], "mid_ticks": li["mid_ticks"],
        "dmid_ticks": li["dmid_ticks"], "cov": li["cov"],
        "cum_ev": fr["cum_events"],
        "ke": [list(map(float, r)) for r in li["ke"]],
        "fb": [list(map(float, r)) for r in li["fb"]],
        "fa": [list(map(float, r)) for r in li["fa"]],
        "vb": [list(map(float, r)) for r in li["vb"]],
        "va": [list(map(float, r)) for r in li["va"]],
    }).with_columns(pl.lit(day).alias("date"), pl.lit(symbol).alias("symbol"))
    marks = marks.with_columns(
        pl.lit(day).alias("date"), pl.lit(symbol).alias("symbol"))
    tr = tr.with_columns(
        pl.lit(day).alias("date"), pl.lit(symbol).alias("symbol"))
    meta = {"date": day, "symbol": symbol, "d_max": li["d_max"],
            "n_gap_splits": fr["n_gap_splits"],
            "gap_s_removed": fr["gap_s_removed"],
            "n_dropped_session": fr["n_dropped_session"],
            "tradable_s": fr["tradable_s"],
            "n_marks": int(len(mk_ts)), "n_packets": int(len(pts)),
            "n_events": fr["n_events_total"], "n_trades": tr.height,
            "n_tr_events": fr["n_trades_total"]}
    return marks, li_df, tr, meta


# ------------------------------------------------------------------- cache

def vol_params(ent_w: int = ENT_W, g_win_ns: int = G_WIN_NS,
               n_trades: int = N_TRADES,
               delta_cap: int = DELTA_MAX_CAP) -> str:
    payload = {"vol": VOL_VERSION, "grid": clocks.GRID_VERSION,
               "gap_s": clocks.GAP_SPLIT_S, "ent_w": ent_w,
               "g_win_ns": g_win_ns, "n_trades": n_trades,
               "delta_cap": delta_cap, "li_levels": LI_LEVELS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def vol_dir(cfg: MMConfig, phash: str | None = None) -> Path:
    return cfg.cache / "vol" / (phash or vol_params())


def _write_day_cache(cfg: MMConfig, phash: str | None, day: str,
                     symbol: str, marks, li_df, tr, meta: dict) -> None:
    d = vol_dir(cfg, phash)
    d.mkdir(parents=True, exist_ok=True)
    marks.write_parquet(d / f"{symbol}_{day}_marks.parquet")
    li_df.write_parquet(d / f"{symbol}_{day}_li.parquet")
    tr.write_parquet(d / f"{symbol}_{day}_trades.parquet")
    (d / f"{symbol}_{day}_meta.json").write_text(json.dumps(meta))


def day_frames(cfg: MMConfig, day: str, symbol: str,
               prev_day: str | None = None, phash: str | None = None,
               verbose: bool = True):
    """Cached build of (marks, li, trades, meta) for one symbol-day."""
    d = vol_dir(cfg, phash)
    pm = d / f"{symbol}_{day}_marks.parquet"
    pl_ = d / f"{symbol}_{day}_li.parquet"
    pt = d / f"{symbol}_{day}_trades.parquet"
    pj = d / f"{symbol}_{day}_meta.json"
    if pm.exists() and pl_.exists() and pt.exists():
        meta = json.loads(pj.read_text()) if pj.exists() else {}
        return (pl.read_parquet(pm), pl.read_parquet(pl_),
                pl.read_parquet(pt), meta)
    t0 = time.time()
    marks, li_df, tr, meta = build_day(cfg, day, symbol, prev_day)
    _write_day_cache(cfg, phash, day, symbol, marks, li_df, tr, meta)
    if verbose:
        print(f"[vol] {symbol} {day}: {meta['n_events']} events, "
              f"{meta['n_packets']} packets, {meta['n_trades']} trades, "
              f"d_max={meta['d_max']} in {time.time()-t0:.1f}s")
    return marks, li_df, tr, meta


# ------------------------------------------------------------------ targets

def feature_rows(tr: pl.DataFrame, li: pl.DataFrame | None,
                 n: int = N_TRADES, delta: int | None = None,
                 g: float | None = None) -> pl.DataFrame:
    """Decision rows on the trade clock: one row per LAST trade of each
    packet. Target RV_n(i) = sum r_j^2 over trades i+1..i+n inside the
    segment (row dropped if the window crosses a segment or hits NaN r);
    r_h = signed sum over the same window; dur_s = ts_{i+n} - ts_i;
    n_ev = raw events with ts in (ts_i, ts_{i+n}].
    Features at i (ts <= ts_i): H, flat120, ret_trail = log mid over the
    last n trades, dS/LV over packets with ts in (ts_{i-n}, ts_i]
    (NaN if li/delta/g missing), mid_t, hour_msk.
    """
    schema = {"t": pl.Int64, "seg": pl.Int64, "i": pl.Int64,
              "rv": pl.Float64, "r_h": pl.Float64, "dur_s": pl.Float64,
              "n_ev": pl.Float64, "ret_trail": pl.Float64,
              "mid_t": pl.Float64, "hour_msk": pl.Int64,
              "H": pl.Float64, "flat120": pl.Float64,
              "dS": pl.Float64, "lv": pl.Float64, "n_pkt": pl.Int64}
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
    # Li window: packets with ts in (ts_{i-n}, ts_i]
    dS = np.full(len(dec), np.nan); lv = np.full(len(dec), np.nan)
    n_ev = np.full(len(dec), np.nan); n_pkt = np.zeros(len(dec), np.int64)
    if li is not None and li.height:
        lts = li["ts"].to_numpy()
        hi = np.searchsorted(lts, ts[dec], "right")
        lo = np.where(has_p, np.searchsorted(
            lts, ts[np.clip(ip, 0, None)], "right"), hi)
        n_pkt = (hi - lo).astype(np.int64)
        dm = li["dmid_ticks"].to_numpy()
        cs_dm2 = np.r_[0.0, np.cumsum(np.where(np.isfinite(dm), dm * dm, 0.0))]
        cnt = np.maximum(hi - lo, 1)
        lv = np.sqrt((cs_dm2[hi] - cs_dm2[lo]) / cnt)
        ce = li["cum_ev"].to_numpy()
        ce_ext = np.r_[np.int64(0), ce]
        n_ev = (ce_ext[np.clip(hi, 0, len(ce))]
                - ce_ext[np.clip(lo, 0, len(ce))]).astype(np.float64)
        if delta is not None and g is not None:
            cs_dS = np.r_[0.0, np.cumsum(np.nan_to_num(
                packet_dS(li, delta, g), nan=0.0))]
            dS = cs_dS[hi] - cs_dS[lo]
    out = pl.DataFrame({
        "t": ts[dec], "seg": sg[dec], "i": dec.astype(np.int64),
        "rv": rv, "r_h": rh, "dur_s": dur, "n_ev": n_ev,
        "ret_trail": ret_trail, "mid_t": mid_t,
        "hour_msk": ((ts[dec] + MSK_OFFSET_NS) // (3600 * NS_PER_S)) % 24,
        "dS": dS, "lv": lv, "n_pkt": n_pkt})
    if "H" in tr.columns:
        out = out.with_columns(pl.Series("H", tr["H"].to_numpy()[dec]))
    if "flat120" in tr.columns:
        out = out.with_columns(
            pl.Series("flat120", tr["flat120"].to_numpy()[dec]))
    return out


# -------------------------------------------------------------- Li features

def _li_arrays(li: pl.DataFrame) -> dict[str, np.ndarray]:
    """Stacked (n, d_max) ingredient matrices for a li frame.

    The (n, d_max) stacking of the list columns is cached on the frame
    object -- callers like fit_delta/delta_corr_curve loop over delta and
    would otherwise re-stack the same columns each pass.
    """
    arrs = getattr(li, "_li_np", None)
    if arrs is None:
        n = li.height
        arrs = {k: np.stack(li[k].to_list()) if n else np.empty((0, 0))
                for k in ("ke", "fb", "fa", "vb", "va")}
        li._li_np = arrs
    return arrs


def _asof_index(src_ts: np.ndarray, src_seg: np.ndarray,
                q_ts: np.ndarray, q_seg: np.ndarray
                ) -> tuple[np.ndarray, np.ndarray]:
    """(index of last src row <= q, whether it is inside q's segment)."""
    idx = np.searchsorted(src_ts, q_ts, "right") - 1
    hit = (idx >= 0) & (idx < len(src_seg))
    hit[hit] &= src_seg[idx[hit]] == q_seg[hit]
    return np.clip(idx, 0, None), hit


def packet_T(li: pl.DataFrame, delta: int, g: float) -> np.ndarray:
    """T_k = KE_k(delta) + g*(f_bid+f_ask)(delta) per packet (delta<=d_max)."""
    a = _li_arrays(li)
    return a["ke"][:, delta - 1] + g * (a["fb"][:, delta - 1]
                                       + a["fa"][:, delta - 1])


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
    a = _li_arrays(li)
    return asof_in_seg(li["ts"].to_numpy(), li["seg"].to_numpy(),
                       a["fb"][:, delta - 1] + a["fa"][:, delta - 1],
                       marks_ts, marks_seg)


def mark_aqv(li: pl.DataFrame, marks_ts: np.ndarray, marks_seg: np.ndarray,
             delta: int) -> np.ndarray:
    """AQV(delta) = V_bid + V_ask (eq.8) of the last packet <= mark."""
    a = _li_arrays(li)
    return asof_in_seg(li["ts"].to_numpy(), li["seg"].to_numpy(),
                       a["vb"][:, delta - 1] + a["va"][:, delta - 1],
                       marks_ts, marks_seg)


def delta_corr_curve(marks_list: list[pl.DataFrame],
                     li_list: list[pl.DataFrame],
                     d_max: int) -> np.ndarray:
    """Pooled corr(dmid_1s, dAQV_1s) for delta = 1..d_max (paper Fig.1b)."""
    dm_parts, dV_parts = [], []
    for marks, li in zip(marks_list, li_list):
        ts = marks["ts"].to_numpy(); sg = marks["seg"].to_numpy()
        mid = marks["mid"].to_numpy()
        same = np.diff(sg, prepend=sg[0] - 1) == 0
        dm_parts.append(np.where(same, np.r_[np.nan, np.diff(mid)], np.nan))
        # AQV(delta) of the last packet <= mark, all deltas at once
        a = _li_arrays(li)
        idx, hit = _asof_index(li["ts"].to_numpy(), li["seg"].to_numpy(),
                               ts, sg)
        V = (a["vb"] + a["va"])[idx, :d_max]
        V[~hit] = np.nan
        dV = np.where(same[:, None],
                      np.vstack([np.full((1, V.shape[1]), np.nan),
                                 np.diff(V, axis=0)]),
                      np.nan)
        dV_parts.append(dV)
    dm = np.concatenate(dm_parts)
    dV_all = np.concatenate(dV_parts) if dV_parts \
        else np.empty((len(dm), d_max))
    out = np.full(d_max, np.nan)
    for delta in range(1, d_max + 1):
        dV = dV_all[:, delta - 1]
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
    a = _li_arrays(li)
    ke = a["ke"][:, delta - 1]
    fb = a["fb"][:, delta - 1]
    fa = a["fa"][:, delta - 1]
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
def _egarch_fc_n(w, b, a, g, r, lens, n):
    """Sum of EGARCH h_{i+1..i+n} at each trade i (day-reset recursion;
    extrapolated steps use E[z]=E[|z|-c]=0)."""
    e_abs = np.sqrt(2 / np.pi)
    out = np.full(len(r), np.nan)
    pos = 0
    for d in range(len(lens)):
        lh = w / (1 - b) if abs(b) < 0.999 else 0.0
        lh = max(-50.0, min(50.0, lh))
        for _ in range(lens[d]):
            rt = r[pos]
            if np.isfinite(rt):
                z = rt / np.exp(0.5 * lh)
                lh = w + b * lh + a * (abs(z) - e_abs) + g * z
            else:
                lh = w + b * lh + a * (0 - e_abs)
            lh = max(-50.0, min(50.0, lh))
            lhk = lh; s = 0.0
            for k in range(n):
                if k > 0:
                    lhk = w + b * lhk
                    lhk = max(-50.0, min(50.0, lhk))
                s += np.exp(lhk)
            out[pos] = s
            pos += 1
    return out


def egarch_forecast_n(params: dict, r_by_day: list[np.ndarray],
                      n: int = N_TRADES) -> list[np.ndarray]:
    """n-trade-ahead variance sum forecasts, day-reset recursion."""
    w, b, a, g = (params["omega"], params["beta"], params["alpha"],
                  params["gamma"])
    r, lens = _flat_days(r_by_day)
    fc = _egarch_fc_n(w, b, a, g, r, lens, n)
    out, pos = [], 0
    for n_ in lens:
        out.append(fc[pos:pos + n_]); pos += n_
    return out


def model_input(rows: pl.DataFrame, tr: pl.DataFrame) -> dict:
    """fit_models input for one day: decision rows + full trade sequence."""
    return {"rows": rows, "r": np.asarray(tr["r"], float),
            "i": rows["i"].to_numpy().astype(np.int64)}


# ------------------------------------------------------------------- scoring

def _stack_rows(days: list[dict], col: str) -> np.ndarray:
    return np.concatenate([d["rows"][col].to_numpy() for d in days]) \
        if days else np.empty(0)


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


def fit_models(train: list[dict], test: list[dict],
               n: int = N_TRADES, n_starts: int = 8,
               seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """Fit all models on train days, forecast test decision rows.

    Each day is model_input(rows, trades): {"rows", "r", "i"} where r is
    the full per-trade return array and i the trade index of each row.
    Returns (predictions DataFrame [model,date,t,h], params dict); h is
    NaN where a model is undefined on the row -- callers intersect.
    Models: NULL, EWMA, EGARCH, SINGHA_Q, SINGHA_FLAG, LI_OLS, LI_Q.
    """
    def cols(d, name):
        return [x["rows"][name].to_numpy() for x in d]

    r_tr = [d["r"] for d in train]; i_tr = [d["i"] for d in train]
    y_tr = cols(train, "rv")
    H_tr = _stack_rows(train, "H"); S_tr = _stack_rows(train, "dS")
    r_te = [d["r"] for d in test]; i_te = [d["i"] for d in test]
    ytr = np.concatenate(y_tr) if y_tr else np.array([0.0])
    mean_rv = float(np.nanmean(ytr))

    flat_r = np.concatenate([r[np.isfinite(r)] for r in r_tr])         if r_tr else np.array([1.0])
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
    raw_eg = at_rows(egarch_forecast_n(eg, r_tr, n), i_tr)
    m = np.isfinite(raw_eg) & np.isfinite(ytr) & (raw_eg > 0)
    c_eg = float(np.mean(ytr[m]) / np.mean(raw_eg[m])) if m.any() else 1.0
    ewma_te = ewma_fc_n(r_te, lam, init, n)
    eg_te = egarch_forecast_n(eg, r_te, n)

    qs = np.array([0.05, 0.2, 0.4, 0.6, 0.8])
    Hq = np.quantile(H_tr[np.isfinite(H_tr)], qs)         if np.isfinite(H_tr).sum() > 10 else np.array([])
    Sq = np.quantile(S_tr[np.isfinite(S_tr)], qs)         if np.isfinite(S_tr).sum() > 10 else np.array([])
    Hb = _bucket_means(H_tr, ytr, Hq); Hb2 = _bucket_means(H_tr, ytr, Hq[:1])
    Sb = _bucket_means(S_tr, ytr, Sq)
    mo = np.isfinite(S_tr) & np.isfinite(ytr)
    if mo.sum() > 3 and np.std(S_tr[mo]) > 0:
        b_ols, a_ols = np.polyfit(S_tr[mo], ytr[mo], 1)
    else:
        b_ols, a_ols = 0.0, mean_rv
    floor_li = 0.01 * mean_rv

    rows = []
    for di, d in enumerate(test):
        rr = d["rows"]; nn = rr.height
        t = rr["t"].to_numpy()
        date = rr["date"][0] if "date" in rr.columns else di
        xH = rr["H"].to_numpy() if "H" in rr.columns else np.full(nn, np.nan)
        xS = rr["dS"].to_numpy() if "dS" in rr.columns else np.full(nn, np.nan)
        raw_e = ewma_te[di][i_te[di]]; raw_g = eg_te[di][i_te[di]]
        cand = {
            "NULL": np.full(nn, mean_rv),
            "EWMA": np.where(np.isfinite(raw_e), c_ewma * raw_e, np.nan),
            "EGARCH": np.where(np.isfinite(raw_g), c_eg * raw_g, np.nan),
            "SINGHA_Q": np.where(np.isfinite(xH),
                                 Hb[np.searchsorted(Hq, xH)], np.nan),
            "SINGHA_FLAG": np.where(np.isfinite(xH),
                                    Hb2[np.searchsorted(Hq[:1], xH)], np.nan),
            "LI_OLS": np.where(np.isfinite(xS),
                               np.maximum(a_ols + b_ols * xS, floor_li), np.nan),
            "LI_Q": np.where(np.isfinite(xS),
                             Sb[np.searchsorted(Sq, xS)], np.nan),
        }
        for model, h in cand.items():
            rows.append(pd.DataFrame({"model": model, "date": date,
                                      "t": t, "h": h}))
    preds = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["model", "date", "t", "h"])
    params = {"mean_rv": mean_rv, "c_ewma": c_ewma, "c_eg": c_eg,
              "lambda": lam, "egarch": eg, "init_var": init,
              "Hq": Hq, "Sq": Sq, "H_buckets": Hb, "S_buckets": Sb,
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
