"""Sampling clocks: window statistics in time / events / trades (packet grid).

Implements the "Trading in Volume Time" comparison on the PACKET grid:
observation points are features packets (one per ts). Raw events are counted
completely but several raw events can share one ts -- mid exists only per
packet, so windows start/end only at packets (grid version "v2").

Samplings:
  - "rolling": EXACT uniform sampling in the clock — one obs per count unit
    (events/trades) or per own-clock breakpoint (time), see rolling_stats.
  - "bars": non-overlapping bars, step = window (article construction).

Statistics are pooled across days via weighted sufficient statistics only.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

from . import data
from .config import MMConfig
from .tape import TRADE

NS_PER_S = 1_000_000_000
MSK_OFFSET_NS = 3 * 3600 * NS_PER_S
DAY_NS = 24 * 3600 * NS_PER_S

GRID_VERSION = "v7"  # v7: gap-split tradable segments; v6 also split non-tradable
SCALES = {
    "1s": NS_PER_S,
    "2s": 2 * NS_PER_S,
    "5s": 5 * NS_PER_S,
    "15s": 15 * NS_PER_S,
    "30s": 30 * NS_PER_S,
    "60s": 60 * NS_PER_S,
    "120s": 120 * NS_PER_S,
    "300s": 300 * NS_PER_S,
}
ACF_LAGS = (1, 2, 5, 10, 20)
CLOCKS = ("time", "events", "trades")
MODES = ("fixed", "adaptive")
SAMPLINGS = ("rolling", "bars")
RETS = ("ticks", "log_bp")
EWMA_SPAN = 5
GAP_SPLIT_S = 600
MIN_K = 20
MIN_N = 5
HIST_H = 2000            # half-ticks: histogram covers |r| <= 1000 ticks
TOD_BUCKET_NS = 3600 * NS_PER_S  # 60 min, article groups by hour
TOD_MIN_N = 50

PACKET_COLS = ["ts_ns", "tradable", "phase", "bid_px", "ask_px"]

# scalar sufficient-statistic columns summed by combine()
_SUM_COLS = (
    ["n", "s_w", "s_r", "s_r2", "s_r3", "s_r4", "s_absr", "w_zero",
     "s_dur", "s_dur2", "s_nev", "s_nev2", "s_ntr", "s_ntr2",
     "n_nonhalf", "n_dup_boundaries",
     "r1_n", "r1_sw", "r1_sx", "r1_sy", "r1_sx2", "r1_sy2", "r1_sxy"]
    + [f"r2k{k}_{s}" for k in ACF_LAGS
       for s in ("n", "sw", "sx", "sy", "sx2", "sy2", "sxy")]
)


# ---------------------------------------------------------------- event grid

def dedupe_trade_legs(tape) -> np.ndarray:
    """Keep-mask on the seq grid: first leg of each trade kept, later legs of
    the same trade_id (trade_id != -1) dropped."""
    keep = np.ones(len(tape.ts), bool)
    tr = (tape.action == TRADE) & (tape.trade_id != -1)
    if tr.any():
        tr_idx = np.flatnonzero(tr)
        _, first = np.unique(tape.trade_id[tr], return_index=True)
        dup = np.ones(len(tr_idx), bool)
        dup[first] = False
        keep[tr_idx[dup]] = False
    return keep


def packet_ok(packets: pl.DataFrame) -> np.ndarray:
    """Eligibility of a packet as a window endpoint: two-sided non-crossed
    book AND inside a tradable segment."""
    return data.valid_book(packets) & packets["tradable"].to_numpy()


def event_frame(cfg: MMConfig, day: str, symbol: str) -> dict:
    """Packet grid for one symbol-day (one row per features packet).

    ``cum_events``/``cum_trades`` count deduped raw events / unique trades
    with ts <= packet ts. ``valid`` = packet_ok; ``logmid_bp`` =
    1e4*log(mid in price units), NaN where mid <= 0 (invalid only for log
    returns). ``tradable_s`` = total duration of tradable segments.
    """
    tape = data.load_raw_tape(cfg, day, symbol)
    keep = dedupe_trade_legs(tape)
    ev_ts = tape.ts[keep]
    ev_trade = np.cumsum((tape.action[keep] == TRADE) & (tape.trade_id[keep] != -1))

    packets = data.load_packets(cfg, day, symbol, PACKET_COLS)
    pts = packets["ts_ns"].cast(pl.Int64).to_numpy()
    trad = packets["tradable"].to_numpy()
    phase = packets["phase"].to_numpy()
    bid = packets["bid_px"].to_numpy().astype("float64")
    ask = packets["ask_px"].to_numpy().astype("float64")
    mid = (bid + ask) / 2.0 / cfg.tick_scaled(symbol)
    mid_px = (bid + ask) / 2.0 / 1e8  # price units
    ok = packet_ok(packets)
    seg = data.seg_ids(trad, phase)
    # split segments at dead holes: a > GAP_SPLIT_S pause inside one segment
    # produces zero-return time windows and a reopening jump in the stats
    dts = np.diff(pts)
    big_gap = dts > int(GAP_SPLIT_S * NS_PER_S)
    # only tradable segments are split (non-tradable ones are invalid anyway)
    gap_split = big_gap & (np.diff(seg) == 0) & trad[1:]
    if gap_split.any():
        seg = np.cumsum(np.r_[True, (np.diff(seg) != 0) | gap_split])
    n_gap_splits = int(gap_split.sum())
    gap_s_removed = float(dts[gap_split].sum() / NS_PER_S)

    e_idx = np.searchsorted(ev_ts, pts, "right")  # events with ts <= ts_p
    cum_events = e_idx.astype(np.int64)
    cum_trades = np.where(e_idx > 0, ev_trade[np.clip(e_idx - 1, 0, None)], 0)

    with np.errstate(invalid="ignore", divide="ignore"):
        logmid = np.where(mid_px > 0, 1e4 * np.log(mid_px), np.nan)

    # tradable seconds = total duration of segments whose flag is tradable
    seg_start = np.flatnonzero(np.r_[True, np.diff(seg) != 0])
    seg_end = np.r_[seg_start[1:] - 1, len(seg) - 1] if len(seg_start) else seg_start
    dur = pts[seg_end] - pts[seg_start]
    tradable_s = float(dur[trad[seg_start]].sum() / NS_PER_S) if len(dur) else 0.0

    return {
        "ts": pts,
        "cum_events": cum_events,
        "cum_trades": cum_trades.astype(np.int64),
        "mid": mid,
        "logmid_bp": logmid,
        "valid": ok,
        "seg": seg,
        "tradable_s": tradable_s,
        "n_gap_splits": n_gap_splits,
        "gap_s_removed": gap_s_removed,
        "n_events_total": int(len(ev_ts)),
        "n_trades_total": int(ev_trade[-1]) if len(ev_trade) else 0,
    }


def activity_dir(cfg: MMConfig) -> Path:
    return cfg.cache / "clocks" / "activity"


def day_activity(cfg: MMConfig, day: str, symbol: str) -> dict:
    """Per-day activity: events, unique trades, tradable seconds, rates.

    Cached under cache/clocks/activity/ (threshold-independent: depends only
    on the raw data for the symbol-day).
    """
    p = activity_dir(cfg) / f"{symbol}_{day}_{GRID_VERSION}.parquet"
    if p.exists():
        return pl.read_parquet(p).to_dicts()[0]
    fr = event_frame(cfg, day, symbol)
    events = fr["n_events_total"]
    trades = fr["n_trades_total"]
    ts = fr["tradable_s"]
    row = {
        "date": day,
        "symbol": symbol,
        "events": events,
        "trades": trades,
        "tradable_s": ts,
        "n_gap_splits": fr["n_gap_splits"],
        "gap_s_removed": fr["gap_s_removed"],
        "event_rate": events / ts if ts > 0 else np.nan,
        "trade_rate": trades / ts if ts > 0 else np.nan,
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([row]).write_parquet(p)
    return row


# ---------------------------------------------------------------- thresholds

def adaptive_rates(rates: list[float], span: int = EWMA_SPAN) -> list[float]:
    """λ̂_d per day: EWMA of previous days' rates, seeded with day-1's own rate.

    Strictly causal: the returned value for day d uses only rates of days < d.
    """
    alpha = 2.0 / (span + 1)
    lam = rates[0]
    out = []
    for r in rates:
        out.append(lam)
        lam = alpha * r + (1 - alpha) * lam
    return out


def fixed_threshold(total_count: float, total_tradable_s: float, dt_ns: int) -> int:
    """N (or K) so that the mean count per window matches a Δ-ns time window."""
    if total_tradable_s <= 0:
        return 1
    return max(1, round(total_count / total_tradable_s * dt_ns / NS_PER_S))


def eligibility(n_fixed: dict, k_fixed: dict,
                min_n: int = MIN_N, min_k: int = MIN_K) -> dict:
    """{scale: eligible} for one symbol's fixed thresholds — commensurate
    durations require N_fixed >= MIN_N and K_fixed >= MIN_K."""
    return {s: (int(n_fixed[s]) >= min_n and int(k_fixed[s]) >= min_k)
            for s in n_fixed}


def params_hash(scales: dict = None, lags=ACF_LAGS, span: int = EWMA_SPAN,
                tod_bucket_ns: int = TOD_BUCKET_NS,
                samplings=SAMPLINGS, hist_h: int = HIST_H,
                min_k: int = MIN_K, min_n: int = MIN_N) -> str:
    payload = {
        "grid": GRID_VERSION,
        "scales": scales or SCALES,
        "lags": list(lags),
        "span": span,
        "tod_bucket_ns": tod_bucket_ns,
        "samplings": list(samplings),
        "hist_h": hist_h,
        "min_k": min_k,
        "min_n": min_n,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()[:12]


def thresh_hash(thresh: dict, warmup: bool = False, scales: dict = None,
                lags=ACF_LAGS, tod_bucket_ns: int = TOD_BUCKET_NS,
                rets=RETS, samplings=SAMPLINGS) -> str:
    """Hash of the exact per-day window sizes: fixed N/K come from the whole
    period, adaptive from previous days -> the cache file must depend on it."""
    payload = {
        "thresh": {f"{c}|{m}": by_scale for (c, m), by_scale in thresh.items()},
        "warmup": bool(warmup),
        "scales": scales or SCALES,
        "lags": list(lags),
        "tod_bucket_ns": tod_bucket_ns,
        "rets": list(rets),
        "samplings": list(samplings),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()[:10]


def stats_dir(cfg: MMConfig, phash: str | None = None) -> Path:
    return cfg.cache / "clocks" / (phash or params_hash())


# ---------------------------------------------------------------- window stats

def window_index(c: np.ndarray, W, kind: str = "ns") -> np.ndarray:
    """Window-start index j(p) for a window of clock width W ending at p.

    "ns" (time): last packet with c <= c_p - W  ('right' - 1, -1 when none).
    "count" (events/trades): FIRST packet with c >= c_p - W ('left') — the
    packet where that count coordinate was realised, same rule as count
    bars and the "current" weights.
    """
    if kind == "ns":
        return np.searchsorted(c, c - W, "right") - 1
    return np.searchsorted(c, c - W, "left")


def window_index_lags(fr: dict, c: np.ndarray, W, lags=ACF_LAGS,
                      kind: str = "ns") -> dict:
    """Shared per-(clock, W) window indices: j(i), j_k(i) per lag, and the
    return-independent part of window validity (same seg, valid book at both
    ends; for count clocks also that the window spans the full W counts,
    i.e. the segment has >= W counts before p — mirrors bars, whose first
    boundary is C_0 + W). Computed once per (clock, scale) and reused across
    samplings and rets.
    """
    n = len(fr["ts"])
    j = window_index(c, W, kind)
    jc = np.clip(j, 0, max(n - 1, 0))
    win_ok = (j >= 0) & (fr["seg"][jc] == fr["seg"]) & fr["valid"] & fr["valid"][jc]
    if kind != "ns" and n:
        # reject partial segment-start windows (fewer than W counts so far)
        seg_start = np.maximum.accumulate(
            np.where(np.r_[True, np.diff(fr["seg"]) != 0], np.arange(n), 0))
        win_ok &= (c - c[seg_start]) >= W
    return {
        "j": j, "jc": jc, "win_ok": win_ok,
        "jk": {k: window_index(c, k * W, kind) for k in set(lags) | {1}},
    }


def clock_weights(c: np.ndarray, seg: np.ndarray,
                  kind: str = "next") -> np.ndarray:
    """Own-clock weight per packet for uniform sampling in that clock.

    kind="next" (time): the state at p persists until p+1 ->
    w_p = c_{p+1} - c_p, 0 at segment ends.
    kind="current" (count clocks): the increment (c_{p-1}, c_p] is realised
    AT packet p (same rule as bars: "first packet with c >= target") ->
    w_p = c_p - c_{p-1}, 0 at segment starts.
    """
    n = len(c)
    w = np.zeros(n, np.float64)
    if kind == "next":
        same = seg[1:] == seg[:-1]
        w[:-1] = np.where(same, c[1:] - c[:-1], 0.0)
    elif kind == "current":
        same = seg[1:] == seg[:-1]
        w[1:] = np.where(same, c[1:] - c[:-1], 0.0)
    else:
        raise ValueError(f"unknown weight kind {kind!r}")
    return w


def _empty_sums(n_tod: int, hist_h: int | None) -> dict:
    out = {c: 0.0 for c in _SUM_COLS} | {
        "tod_n": [0] * n_tod,
        "tod_w": [0.0] * n_tod,
        "tod_sabs": [0.0] * n_tod,
        "tod_sr2": [0.0] * n_tod,
    }
    out["hist"] = [0.0] * (2 * hist_h + 3) if hist_h else None
    return out


def _pair_sums(x: np.ndarray, y: np.ndarray, w: np.ndarray,
               m: np.ndarray) -> dict:
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "sw": 0.0, "sx": 0.0, "sy": 0.0,
                "sx2": 0.0, "sy2": 0.0, "sxy": 0.0}
    xv, yv, wv = x[m], y[m], w[m]
    return {
        "n": n,
        "sw": float(wv.sum()),
        "sx": float((wv * xv).sum()), "sy": float((wv * yv).sum()),
        "sx2": float((wv * xv * xv).sum()),
        "sy2": float((wv * yv * yv).sum()),
        "sxy": float((wv * xv * yv).sum()),
    }


def _fill_sums(out: dict, r: np.ndarray, dur: np.ndarray, nev: np.ndarray,
               ntr: np.ndarray, w: np.ndarray, m: np.ndarray,
               ts: np.ndarray, tod_bucket_ns: int, nb: int,
               hist_h: int | None) -> None:
    """Weighted moment/activity/ToD/histogram sums for valid windows mask m."""
    nv = int(m.sum())
    out["n"] = nv
    if not nv:
        return
    wv = w[m]
    rv = r[m]
    sw = float(wv.sum())
    out["s_w"] = sw
    wr = wv * rv
    out["s_r"] = float(wr.sum())
    out["s_r2"] = float((wr * rv).sum())
    out["s_r3"] = float((wr * rv * rv).sum())
    out["s_r4"] = float((wr * rv * rv * rv).sum())
    out["s_absr"] = float((wv * np.abs(rv)).sum())
    out["w_zero"] = float(wv[rv == 0].sum())
    for key, arr in (("dur", dur), ("nev", nev), ("ntr", ntr)):
        a = arr[m]
        wa = wv * a
        out[f"s_{key}"] = float(wa.sum())
        out[f"s_{key}2"] = float((wa * a).sum())

    # time-of-day buckets (MSK) of the window-ending observation
    b = (((ts[m] + MSK_OFFSET_NS) % DAY_NS) // tod_bucket_ns).astype(np.int64)
    out["tod_n"] = np.bincount(b, minlength=nb).astype(np.int64).tolist()
    out["tod_w"] = np.bincount(b, weights=wv, minlength=nb).tolist()
    out["tod_sabs"] = np.bincount(b, weights=wv * np.abs(rv), minlength=nb).tolist()
    out["tod_sr2"] = np.bincount(b, weights=wr * rv, minlength=nb).tolist()

    if hist_h is not None:
        half = 2.0 * rv
        out["n_nonhalf"] = int((np.abs(half - np.round(half)) > 1e-9).sum())
        hi = np.clip(np.round(half).astype(np.int64) + hist_h + 1, 0, 2 * hist_h + 2)
        out["hist"] = np.bincount(hi, weights=wv, minlength=2 * hist_h + 3).tolist()


def window_stats(fr: dict, c: np.ndarray, W, w: np.ndarray,
                 lags=ACF_LAGS, tod_bucket_ns: int = TOD_BUCKET_NS,
                 value: np.ndarray | None = None,
                 pre: dict | None = None,
                 hist_h: int | None = None,
                 kind: str = "ns") -> dict:
    """Weighted sufficient statistics of rolling windows of width W.

    A window ending at packet p starts at j(p); it is valid iff j >= 0, both
    endpoints carry a valid book and the same segment id, and the ``value``
    series is finite at both ends. ``w``: per-observation weight of the
    sampling (own-clock increment or raw-event count).
    """
    n = len(fr["ts"])
    nb = int(DAY_NS // tod_bucket_ns)
    out = _empty_sums(nb, hist_h)
    if n == 0:
        return out

    pre = pre or window_index_lags(fr, c, W, lags, kind)
    j, jc = pre["j"], pre["jc"]
    v = fr["mid"] if value is None else np.asarray(value, np.float64)
    win_ok = pre["win_ok"] & np.isfinite(v) & np.isfinite(v[jc])
    r = v - v[jc]
    dur = (fr["ts"] - fr["ts"][jc]) / NS_PER_S
    nev = (fr["cum_events"] - fr["cum_events"][jc]).astype("float64")
    ntr = (fr["cum_trades"] - fr["cum_trades"][jc]).astype("float64")

    m = win_ok
    _fill_sums(out, r, dur, nev, ntr, w, m, fr["ts"], tod_bucket_ns, nb, hist_h)

    r2 = r * r
    for k in lags:
        jk = pre["jk"][k]
        jkc = np.clip(jk, 0, n - 1)
        okk = win_ok & (jk >= 0) & win_ok[jkc] & (fr["seg"][jkc] == fr["seg"])
        ps = _pair_sums(r2, r2[jkc], w, okk)
        for s, v_ in ps.items():
            out[f"r2k{k}_{s}"] = v_
        if k == 1:
            ps1 = _pair_sums(r, r[jkc], w, okk)
            for s, v_ in ps1.items():
                out[f"r1_{s}"] = v_
    if 1 not in lags:
        jk = pre["jk"][1]
        jkc = np.clip(jk, 0, n - 1)
        okk = win_ok & (jk >= 0) & win_ok[jkc] & (fr["seg"][jkc] == fr["seg"])
        ps1 = _pair_sums(r, r[jkc], w, okk)
        for s, v_ in ps1.items():
            out[f"r1_{s}"] = v_
    return out


def bar_stats(fr: dict, c: np.ndarray, W, is_time: bool,
              lags=ACF_LAGS, tod_bucket_ns: int = TOD_BUCKET_NS,
              value: np.ndarray | None = None,
              hist_h: int | None = None, phase: int = 0) -> dict:
    """Non-overlapping bars of clock width W (article construction).

    Per segment, C_0 = c at the first valid packet, boundaries C_0 + phase +
    k*W for k = 0..nmax. Time bars: endpoint = last packet with ts <=
    boundary. Count clocks: endpoint = first packet with c >= boundary.
    Duplicate boundary indices are dropped for count clocks only (one packet
    crossing several thresholds => one longer bar; counted in
    n_dup_boundaries; a packetless time interval is a quiet bar, kept).
    Bar weight = 1.
    """
    n = len(fr["ts"])
    nb = int(DAY_NS // tod_bucket_ns)
    out = _empty_sums(nb, hist_h)
    if n == 0:
        return out

    v = fr["mid"] if value is None else np.asarray(value, np.float64)
    ts, seg = fr["ts"], fr["seg"]
    starts = np.flatnonzero(np.r_[True, np.diff(seg) != 0])
    ends = np.r_[starts[1:] - 1, n - 1]

    b_list = []          # boundary packet indices per bar, with seg start
    n_dup = 0
    for s, e in zip(starts, ends):
        vseg = fr["valid"][s:e + 1]
        if not vseg.any():
            continue
        first_valid = s + int(np.flatnonzero(vseg)[0])
        cseg = c[s:e + 1]
        C0 = c[first_valid]
        nmax = int((cseg[-1] - C0 - phase) // W)
        if nmax < 0:
            continue
        targets = C0 + phase + np.arange(0, nmax + 1, dtype=np.int64) * W
        if is_time:
            bounds = np.searchsorted(cseg, targets, "right") - 1 + s
        else:
            bounds = np.searchsorted(cseg, targets, "left") + s
        if not is_time:
            # one packet crossing several count thresholds => one longer bar
            keepb = np.r_[True, np.diff(bounds) > 0]
            n_dup += int((~keepb).sum())
            bounds = bounds[keepb]
        if len(bounds) >= 2:
            b_list.append(bounds)
    out["n_dup_boundaries"] = n_dup
    if not b_list:
        return out

    bp = np.concatenate(b_list)
    # which segment each boundary belongs to (same-seg check for pairs)
    bseg = seg[bp]
    bi, bj = bp[1:], bp[:-1]
    bar_ok = (fr["valid"][bi] & fr["valid"][bj]
              & np.isfinite(v[bi]) & np.isfinite(v[bj])
              & (bseg[1:] == bseg[:-1]))
    r = v[bi] - v[bj]
    # time bars have fixed duration = the clock interval (even when the same
    # packet closes several consecutive boundaries); count bars measure the
    # wall time the count took to accumulate
    dur = (np.full(len(bi), W / NS_PER_S) if is_time
           else (ts[bi] - ts[bj]) / NS_PER_S)
    nev = (fr["cum_events"][bi] - fr["cum_events"][bj]).astype("float64")
    ntr = (fr["cum_trades"][bi] - fr["cum_trades"][bj]).astype("float64")
    w1 = np.ones(len(bi), np.float64)
    _fill_sums(out, r, dur, nev, ntr, w1, bar_ok, ts[bi], tod_bucket_ns, nb,
               hist_h)

    # ACF over bars: pair (bar i, bar i-k), both valid, same segment
    r2 = r * r
    for k in lags:
        okk = np.zeros(len(bi), bool)
        okk[k:] = (bar_ok[k:] & bar_ok[:-k]
                   & (bseg[1:][k:] == bseg[1:][:-k]))
        ps = _pair_sums(r2, np.r_[np.zeros(k), r2[:-k]], w1, okk)
        for s, v_ in ps.items():
            out[f"r2k{k}_{s}"] = v_
        if k == 1:
            ps1 = _pair_sums(r, np.r_[np.zeros(1), r[:-1]], w1, okk)
            for s, v_ in ps1.items():
                out[f"r1_{s}"] = v_
    if 1 not in lags:
        okk = np.zeros(len(bi), bool)
        okk[1:] = bar_ok[1:] & bar_ok[:-1] & (bseg[1:][1:] == bseg[1:][:-1])
        ps1 = _pair_sums(r, np.r_[np.zeros(1), r[:-1]], w1, okk)
        for s, v_ in ps1.items():
            out[f"r1_{s}"] = v_
    return out


def rolling_stats(fr: dict, c: np.ndarray, W, is_time: bool,
                  lags=ACF_LAGS, tod_bucket_ns: int = TOD_BUCKET_NS,
                  value: np.ndarray | None = None,
                  hist_h: int | None = None) -> dict:
    """EXACT uniform-in-own-clock sampling ("rolling").

    Count clocks: one observation per unit u = W..C (weight 1). End packet
    e(u) = first packet with c >= u; start packet e(u - W); valid iff both
    endpoints valid & same seg, value finite at both ends, and
    u - W >= c at the segment's first valid packet (mirrors bars' C_0).
    Lag-k pairs the u-window with the (u - k*W)-window.

    Time clock: per segment, breakpoints G = unique(ts_p U (ts_p + W))
    clipped to [ts_first_valid + W, ts_seg_end]. Observation at g: end =
    last packet with ts <= g, start = last packet with ts <= g - W, weight
    g_next - g in seconds (the state at g is exactly what a uniform sampler
    sees over [g, g_next): no ts inside the interval changes end, and no
    ts + W inside changes start). Window duration = W exactly. Lag-k pairs
    the g-window with the window evaluated at g - k*W (end = last ts <=
    g - k*W); the lagged window's weight is not refined — noted as an
    approximation for lags.
    """
    n = len(fr["ts"])
    nb = int(DAY_NS // tod_bucket_ns)
    out = _empty_sums(nb, hist_h)
    if n == 0:
        return out
    v = fr["mid"] if value is None else np.asarray(value, np.float64)
    ts, seg, valid = fr["ts"], fr["seg"], fr["valid"]
    ce, ct = fr["cum_events"], fr["cum_trades"]
    lags_all = sorted(set(lags) | {1})
    starts = np.flatnonzero(np.r_[True, np.diff(seg) != 0])
    ends = np.r_[starts[1:] - 1, n - 1]
    INT64MAX = np.int64(2**62)

    if is_time:
        E_l, S_l, W_l, L_l = [], [], [], {k: ([], []) for k in lags_all}
        for s, e in zip(starts, ends):
            vseg = valid[s:e + 1]
            if not vseg.any():
                continue
            fv = s + int(np.flatnonzero(vseg)[0])
            tseg = ts[s:e + 1]
            g = np.unique(np.concatenate([tseg, tseg + W]))
            g = g[(g >= ts[fv] + W) & (g <= ts[e])]
            if len(g) == 0:
                continue
            E_l.append(s + np.searchsorted(tseg, g, "right") - 1)
            S_l.append(s + np.searchsorted(tseg, g - W, "right") - 1)
            w = np.zeros(len(g))
            w[:-1] = np.diff(g) / NS_PER_S
            W_l.append(w)
            for k in lags_all:
                L_l[k][0].append(s + np.searchsorted(tseg, g - k * W, "right") - 1)
                L_l[k][1].append(s + np.searchsorted(tseg, g - (k + 1) * W, "right") - 1)
        if not E_l:
            return out
        end = np.concatenate(E_l)
        st = np.concatenate(S_l)
        w = np.concatenate(W_l)
        dur = np.full(len(end), W / NS_PER_S)
        lag_ok = {}
        lag_end2, lag_start2 = {}, {}
        for k in lags_all:
            e2 = np.concatenate(L_l[k][0])
            s2 = np.concatenate(L_l[k][1])
            lag_end2[k], lag_start2[k] = e2, s2
            lag_ok[k] = ((e2 >= 0) & (s2 >= 0) & valid[e2] & valid[s2]
                         & (seg[e2] == seg[np.concatenate(E_l)]))
    else:
        C = int(c[-1])
        if C <= W:
            return out
        # c0[packet] = c at its segment's first valid packet (INT64MAX if none)
        c0 = np.full(n, INT64MAX)
        for s, e in zip(starts, ends):
            vseg = valid[s:e + 1]
            if vseg.any():
                fv = s + int(np.flatnonzero(vseg)[0])
                c0[s:e + 1] = c[fv]
        E = np.searchsorted(c, np.arange(0, C + 1, dtype=np.int64), "left")
        # E[u] = e(u) = first packet with c >= u, for u = 0..C
        u = np.arange(W, C + 1, dtype=np.int64)    # observation units
        end, st = E[u], E[u - W]
        w = np.ones(len(u), np.float64)
        dur = (ts[end] - ts[st]) / NS_PER_S
        lag_end2, lag_start2, lag_ok = {}, {}, {}
        for k in lags_all:
            have = u - (k + 1) * W >= 0
            e2 = E[np.clip(u - k * W, 0, C)]
            s2 = E[np.clip(u - (k + 1) * W, 0, C)]
            lag_end2[k], lag_start2[k] = e2, s2
            lag_ok[k] = (have & valid[e2] & valid[s2]
                         & (seg[e2] == seg[end])
                         & ((u - (k + 1) * W) >= c0[e2]))
        m_base_extra = (u - W) >= c0[end]
        # folded into m below

    r = v[end] - v[st]
    if not is_time:
        m_extra = m_base_extra
    else:
        m_extra = np.ones(len(end), bool)
    m = (valid[end] & valid[st] & (seg[end] == seg[st])
         & np.isfinite(v[end]) & np.isfinite(v[st]) & m_extra)
    nev = (ce[end] - ce[st]).astype("float64")
    ntr = (ct[end] - ct[st]).astype("float64")
    _fill_sums(out, r, dur, nev, ntr, w, m, ts[end], tod_bucket_ns, nb, hist_h)

    r2 = r * r
    for k in lags:
        e2, s2 = lag_end2[k], lag_start2[k]
        ry = v[e2] - v[s2]
        okk = (m & lag_ok[k] & np.isfinite(ry))
        ps = _pair_sums(r2, ry * ry, w, okk)
        for s_, v_ in ps.items():
            out[f"r2k{k}_{s_}"] = v_
        if k == 1:
            ps1 = _pair_sums(r, ry, w, okk)
            for s_, v_ in ps1.items():
                out[f"r1_{s_}"] = v_
    if 1 not in lags:
        e2, s2 = lag_end2[1], lag_start2[1]
        ry = v[e2] - v[s2]
        okk = m & lag_ok[1] & np.isfinite(ry)
        ps1 = _pair_sums(r, ry, w, okk)
        for s_, v_ in ps1.items():
            out[f"r1_{s_}"] = v_
    return out


# ---------------------------------------------------------------- run / cache

def run_symbol_day(cfg: MMConfig, day: str, symbol: str, thresh: dict,
                   scales: dict = None, lags=ACF_LAGS,
                   phash: str | None = None, warmup: bool = False,
                   tod_bucket_ns: int = TOD_BUCKET_NS, rets=RETS,
                   samplings=SAMPLINGS, hist_h: int = HIST_H,
                   min_k: int = MIN_K, min_n: int = MIN_N,
                   verbose: bool = True) -> Path:
    """Compute (or reuse cached) day stats; returns the parquet path.

    ``thresh``: {(clock, mode): {scale_name: W}} for the count clocks.
    The time clock always uses W = Δ ns. All three samplings x ``rets`` are
    computed in one pass (index/validity shared). Cached under
    cfg.cache/"clocks"/<phash>/<symbol>_<date>_<thash>.parquet.
    """
    scales = scales or SCALES
    thash = thresh_hash(thresh, warmup, scales, lags, tod_bucket_ns, rets,
                        samplings)
    d = stats_dir(cfg, phash)
    out = d / f"{symbol}_{day}_{thash}.parquet"
    if out.exists():
        return out
    t0 = time.monotonic()
    fr = event_frame(cfg, day, symbol)
    vmap = {"ticks": "mid", "log_bp": "logmid_bp"}
    min_w = {"events": min_n, "trades": min_k}
    rows = []
    for sname, dt_ns in scales.items():
        specs = [("time", "fixed", dt_ns)]
        for (clock, mode), by_scale in sorted(thresh.items()):
            if sname in by_scale:
                specs.append((clock, mode, int(by_scale[sname])))
        for clock, mode, W in specs:
            c, _ = clock_coord(fr, clock)
            below = bool(mode == "adaptive" and clock in min_w
                         and W < min_w[clock])
            for ret in rets:
                value = fr[vmap[ret]]
                hh = hist_h if ret == "ticks" else None
                for sampling in samplings:
                    if sampling == "bars":
                        st = bar_stats(fr, c, W, is_time=(clock == "time"),
                                       lags=lags, tod_bucket_ns=tod_bucket_ns,
                                       value=value, hist_h=hh)
                    else:  # "rolling": exact uniform own-clock sampling
                        st = rolling_stats(fr, c, W, is_time=(clock == "time"),
                                           lags=lags,
                                           tod_bucket_ns=tod_bucket_ns,
                                           value=value, hist_h=hh)
                    rows.append({
                        "symbol": symbol, "date": day, "clock": clock,
                        "scale": sname, "mode": mode, "sampling": sampling,
                        "ret": ret, "W": int(W),
                        "clamped": bool(clock != "time" and W <= 1),
                        "below_min": below,
                        "warmup": bool(warmup and mode == "adaptive"),
                        "n_gap_splits": fr["n_gap_splits"],
                        "gap_s_removed": fr["gap_s_removed"],
                        **st,
                    })
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(out)
    if verbose:
        print(f"[clocks] {symbol} {day}: {fr['n_events_total']} events, "
              f"{len(fr['ts'])} packets, {len(rows)} rows "
              f"in {time.monotonic() - t0:.1f}s -> {out.name}")
    return out


def clock_coord(fr: dict, clock: str):
    """(coordinate array, coordinate kind) for the given clock."""
    if clock == "time":
        return fr["ts"], "ns"
    if clock == "events":
        return fr["cum_events"].astype(np.int64), "count"
    if clock == "trades":
        return fr["cum_trades"].astype(np.int64), "count"
    raise ValueError(f"unknown clock {clock!r}")


# ---------------------------------------------------------------- combine

def _wcorr(sw, sx, sy, sx2, sy2, sxy):
    """Weighted Pearson correlation from weighted pair sums."""
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = sxy / sw - (sx / sw) * (sy / sw)
        vx = sx2 / sw - (sx / sw) ** 2
        vy = sy2 / sw - (sy / sw) ** 2
        return np.where((sw > 0) & (vx > 0) & (vy > 0),
                        cov / np.sqrt(vx * vy), np.nan)


def _cv(sx, sx2, sw):
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sx / sw
        var = sx2 / sw - mean * mean
        return np.where((sw > 0) & (mean != 0),
                        np.sqrt(np.maximum(var, 0)) / np.abs(mean), np.nan)


def _hist_metrics(hist: list[float]) -> dict:
    """Quantiles of |r|, tail ratio and nonzero excess kurtosis from a pooled
    half-tick histogram [under, bins(-H..H), overflow]."""
    h = np.asarray(hist, dtype="float64")
    H = (len(h) - 3) // 2
    w_bins = h[1:-1]
    under, over = h[0], h[-1]
    centers = (np.arange(-H, H + 1) - 0.0) / 2.0  # half-tick index -> ticks
    tot = h.sum()
    out = {"hist_overflow": bool(over > 0)}
    if tot <= 0:
        return out | {"q50_abs": np.nan, "q90_abs": np.nan, "q99_abs": np.nan,
                      "tail_ratio": np.nan, "kurt_nonzero": np.nan}
    # |r|: fold signed histogram, under/overflow mass sits beyond H
    fold = np.empty(H + 1)
    fold[0] = w_bins[H]
    fold[1:] = w_bins[H + 1:] + w_bins[H - 1::-1]  # |k| = 1..H half-ticks
    ks = np.arange(H + 1) / 2.0
    masses = np.r_[fold, over + under]       # last = |r| > H half-ticks
    cum = np.cumsum(masses) / tot
    qs = {}
    for q, name in ((0.5, "q50_abs"), (0.9, "q90_abs"), (0.99, "q99_abs")):
        i = int(np.searchsorted(cum, q))
        i = min(i, len(ks))
        qs[name] = float(ks[i]) if i < len(ks) else float(ks[-1])
    out.update(qs)
    out["tail_ratio"] = (qs["q99_abs"] / qs["q90_abs"]
                         if qs["q90_abs"] else np.nan)
    # nonzero excess kurtosis from bin centers (ticks); overflow excluded
    m = np.abs(centers) > 0
    wv, xv = w_bins[m], centers[m]
    sw = wv.sum()
    if sw <= 0:
        out["kurt_nonzero"] = np.nan
    else:
        mu = (wv * xv).sum() / sw
        v2 = (wv * (xv - mu) ** 2).sum() / sw
        v4 = (wv * (xv - mu) ** 4).sum() / sw
        out["kurt_nonzero"] = float(v4 / v2**2 - 3.0) if v2 > 0 else np.nan
    return out


def combine(stats_df: pl.DataFrame, by: list[str] | str,
            lags=ACF_LAGS, tod_min_n: int = TOD_MIN_N,
            tod_bucket_ns: int = TOD_BUCKET_NS):
    """Pool weighted sufficient statistics into summary + ToD tables.

    ``by``: grouping columns (e.g. ["family", "clock", "scale", "mode",
    "sampling", "ret"]). Returns (summary_df, tod_df).
    """
    if isinstance(by, str):
        by = [by]
    gkeys = by if by else ["_all_"]
    if not by:
        stats_df = stats_df.with_columns(pl.lit(1).alias("_all_"))
    nb = int(DAY_NS // tod_bucket_ns)
    list_cols = [tc for tc in ("tod_n", "tod_w", "tod_sabs", "tod_sr2")
                 if tc in stats_df.columns]
    has_hist = ("hist" in stats_df.columns
                and isinstance(stats_df.schema["hist"], pl.List)
                and stats_df["hist"].drop_nulls().len() > 0)
    aggs = [pl.col(c).sum() for c in _SUM_COLS if c in stats_df.columns]
    aggs += [
        pl.concat_list(pl.col(tc).list.get(i).sum() for i in range(nb)
                       ).alias(tc)
        for tc in list_cols
    ]
    if has_hist:
        hlen = stats_df["hist"].list.len().max()
        aggs.append(
            pl.concat_list(
                pl.when(pl.col("hist").is_not_null())
                .then(pl.col("hist").list.get(i)).otherwise(0.0).sum()
                for i in range(hlen)
            ).alias("hist"))
    g = stats_df.group_by(gkeys).agg(aggs)

    sw = g["s_w"].to_numpy().astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        e1 = g["s_r"].to_numpy() / np.maximum(sw, 1e-300)
        e2 = g["s_r2"].to_numpy() / np.maximum(sw, 1e-300)
        e3 = g["s_r3"].to_numpy() / np.maximum(sw, 1e-300)
        e4 = g["s_r4"].to_numpy() / np.maximum(sw, 1e-300)
        var = e2 - e1**2
        m4 = e4 - 4 * e1 * e3 + 6 * e1**2 * e2 - 3 * e1**4
        ex_kurt = np.where(var > 0, m4 / var**2 - 3.0, np.nan)

    out = {
        "n_windows": g["n"].to_numpy().astype(np.int64),
        "w_sum": sw,
        "mean_r": e1,
        "std_r": np.sqrt(np.maximum(var, 0)),
        "excess_kurtosis": ex_kurt,
        "zero_share": g["w_zero"].to_numpy() / np.maximum(sw, 1e-300),
        "mean_dur_s": g["s_dur"].to_numpy() / np.maximum(sw, 1e-300),
        "cv_dur": _cv(g["s_dur"].to_numpy(), g["s_dur2"].to_numpy(), sw),
        "mean_n_events": g["s_nev"].to_numpy() / np.maximum(sw, 1e-300),
        "cv_n_events": _cv(g["s_nev"].to_numpy(), g["s_nev2"].to_numpy(), sw),
        "mean_n_trades": g["s_ntr"].to_numpy() / np.maximum(sw, 1e-300),
        "cv_n_trades": _cv(g["s_ntr"].to_numpy(), g["s_ntr2"].to_numpy(), sw),
        **({} if "n_nonhalf" not in g.columns else {
            "n_nonhalf": g["n_nonhalf"].to_numpy().astype(np.int64)}),
        **({} if "n_dup_boundaries" not in g.columns else {
            "n_dup_boundaries": g["n_dup_boundaries"].to_numpy().astype(np.int64)}),
        "acf_r_1": _wcorr(g["r1_sw"].to_numpy(), g["r1_sx"].to_numpy(),
                          g["r1_sy"].to_numpy(), g["r1_sx2"].to_numpy(),
                          g["r1_sy2"].to_numpy(), g["r1_sxy"].to_numpy()),
    }
    cv_nev = out["cv_n_events"]
    cv_ntr = out["cv_n_trades"]
    out["pred_excess_kurt_events"] = 3.0 * cv_nev**2
    out["pred_excess_kurt_trades"] = 3.0 * cv_ntr**2
    for k in lags:
        pre = f"r2k{k}_"
        out[f"acf_r2_{k}"] = _wcorr(
            g[f"{pre}sw"].to_numpy(), g[f"{pre}sx"].to_numpy(),
            g[f"{pre}sy"].to_numpy(), g[f"{pre}sx2"].to_numpy(),
            g[f"{pre}sy2"].to_numpy(), g[f"{pre}sxy"].to_numpy())

    summary = g.select(gkeys).with_columns(**out)

    # per-day variance normalisation: pool standardised moments across days.
    # Only meaningful when days are pooled inside a group.
    if "date" not in by and "date" in stats_df.columns:
        kd = stats_df.group_by(gkeys + ["date"]).agg(
            pl.col("s_w").sum(), pl.col("s_r").sum(), pl.col("s_r2").sum(),
            pl.col("s_r3").sum(), pl.col("s_r4").sum())
        swd = kd["s_w"].to_numpy().astype("float64")
        with np.errstate(invalid="ignore", divide="ignore"):
            e1d = kd["s_r"].to_numpy() / np.maximum(swd, 1e-300)
            e2d = kd["s_r2"].to_numpy() / np.maximum(swd, 1e-300)
            e3d = kd["s_r3"].to_numpy() / np.maximum(swd, 1e-300)
            e4d = kd["s_r4"].to_numpy() / np.maximum(swd, 1e-300)
            vard = e2d - e1d**2
            m4d = e4d - 4 * e1d * e3d + 6 * e1d**2 * e2d - 3 * e1d**4
        contrib = swd * np.where(vard > 0, m4d / vard**2, np.nan)
        gdd = (kd.select(gkeys)
               .with_columns(pl.Series("sw", swd), pl.Series("contrib", contrib))
               .group_by(gkeys)
               .agg((pl.col("contrib").sum() / pl.col("sw").sum() - 3.0)
                    .alias("excess_kurtosis_dnorm")))
        summary = summary.join(gdd, on=gkeys, how="left")

    # histogram-derived metrics per group
    if has_hist:
        hcols = {"q50_abs": [], "q90_abs": [], "q99_abs": [],
                 "tail_ratio": [], "kurt_nonzero": [], "hist_overflow": []}
        for row in g.iter_rows(named=True):
            hm = _hist_metrics(row["hist"]) if row["hist"] is not None else {}
            for c in hcols:
                hcols[c].append(hm.get(c, np.nan))
        summary = summary.with_columns(
            *[pl.Series(c, hcols[c]) for c in hcols])

    # --- time-of-day table (weighted mean|r| per bucket) ---
    tod_rows = []
    for row in g.iter_rows(named=True):
        tn = np.asarray(row["tod_n"], dtype="float64")
        tw = np.asarray(row["tod_w"], dtype="float64")
        sa = np.asarray(row["tod_sabs"], dtype="float64")
        mean_abs = sa / np.maximum(tw, 1e-300)
        overall = sa.sum() / max(tw.sum(), 1e-300)
        good = tn >= tod_min_n
        tod_cv = float(np.std(mean_abs[good]) / np.mean(mean_abs[good])) \
            if good.sum() >= 2 and np.mean(mean_abs[good]) != 0 else np.nan
        for b in range(nb):
            tod_rows.append({
                **{k: row[k] for k in by},
                "bucket": b,
                "n": int(tn[b]),
                "w": float(tw[b]),
                "mean_abs_r": float(mean_abs[b]) if tw[b] > 0 else np.nan,
                "rel_abs_r": float(mean_abs[b] / overall)
                if tw[b] > 0 and overall else np.nan,
                "tod_cv": tod_cv,
            })
    tod = pl.DataFrame(tod_rows) if tod_rows else pl.DataFrame()
    if tod.height:
        if by:
            cv_tbl = tod.group_by(by).agg(pl.col("tod_cv").first())
            summary = summary.join(cv_tbl, on=by, how="left")
        else:
            summary = summary.with_columns(
                pl.lit(tod["tod_cv"][0]).alias("tod_cv"))
    return summary, tod
