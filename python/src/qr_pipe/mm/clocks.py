"""Sampling clocks: rolling-window return statistics in time / events / trades.

Implements the "Trading in Volume Time" comparison: the same symbol-day event
grid is measured in three clocks -- wall-clock ns, event count, unique-trade
count. For every event i the window ends at i and starts at j(i), the last
event whose clock coordinate is <= c_i - W; windows are evaluated at a step of
exactly one event (rolling, fixed size W in units of the clock).

Statistics are pooled across days via sufficient statistics only (moment sums
and pair sums) -- no per-event arrays are stored across days.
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

SCALES = {
    "100ms": 100_000_000,
    "500ms": 500_000_000,
    "1s": NS_PER_S,
    "5s": 5 * NS_PER_S,
    "15s": 15 * NS_PER_S,
    "60s": 60 * NS_PER_S,
}
ACF_LAGS = (1, 2, 5, 10, 20)
CLOCKS = ("time", "events", "trades")
MODES = ("fixed", "adaptive")
EWMA_SPAN = 5
TOD_BUCKET_NS = 30 * 60 * NS_PER_S
N_TOD = DAY_NS // TOD_BUCKET_NS  # 48
TOD_MIN_N = 50

PACKET_COLS = ["ts_ns", "tradable", "phase", "bid_px", "ask_px"]

# scalar sufficient-statistic columns summed by combine()
_SUM_COLS = (
    ["n", "s_r", "s_r2", "s_r3", "s_r4", "s_absr", "n_zero",
     "s_dur", "s_dur2", "s_nev", "s_nev2", "s_ntr", "s_ntr2",
     "r1_n", "r1_sx", "r1_sy", "r1_sx2", "r1_sy2", "r1_sxy"]
    + [f"r2k{k}_{s}" for k in ACF_LAGS
       for s in ("n", "sx", "sy", "sx2", "sy2", "sxy")]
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
    """Event grid for one symbol-day, decorated with book state.

    One event = one raw_events row (seq order), with duplicate trade legs
    removed. Each event inherits mid (in ticks), valid flag and segment id of
    the last packet with ts_ns <= event ts (asof join).
    """
    tape = data.load_raw_tape(cfg, day, symbol)
    keep = dedupe_trade_legs(tape)
    ts = tape.ts[keep]
    is_trade = (tape.action[keep] == TRADE) & (tape.trade_id[keep] != -1)

    packets = data.load_packets(cfg, day, symbol, PACKET_COLS)
    pts = packets["ts_ns"].cast(pl.Int64).to_numpy()
    trad = packets["tradable"].to_numpy()
    phase = packets["phase"].to_numpy()
    bid = packets["bid_px"].to_numpy().astype("float64")
    ask = packets["ask_px"].to_numpy().astype("float64")
    mid = (bid + ask) / 2.0 / cfg.tick_scaled(symbol)
    ok = packet_ok(packets)
    seg = data.seg_ids(trad, phase)

    idx = np.searchsorted(pts, ts, "right") - 1
    has = idx >= 0
    ic = np.clip(idx, 0, max(len(pts) - 1, 0))
    ev_mid = np.where(has, mid[ic], np.nan)
    ev_valid = has & ok[ic] & np.isfinite(ev_mid)
    ev_seg = np.where(has, seg[ic], -1)

    # tradable seconds = total duration of segments whose flag is tradable
    seg_start = np.flatnonzero(np.r_[True, np.diff(seg) != 0])
    seg_end = np.r_[seg_start[1:] - 1, len(seg) - 1] if len(seg_start) else seg_start
    dur = pts[seg_end] - pts[seg_start]
    tradable_s = float(dur[trad[seg_start]].sum() / NS_PER_S) if len(dur) else 0.0

    return {
        "ts": ts,
        "is_trade": is_trade,
        "cum_trades": np.cumsum(is_trade),
        "mid": ev_mid,
        "valid": ev_valid,
        "seg": ev_seg,
        "tradable_s": tradable_s,
    }


def activity_dir(cfg: MMConfig) -> Path:
    return cfg.cache / "clocks" / "activity"


def day_activity(cfg: MMConfig, day: str, symbol: str) -> dict:
    """Per-day activity: events, unique trades, tradable seconds, rates.

    Cached under cache/clocks/activity/ (threshold-independent: depends only
    on the raw data for the symbol-day).
    """
    p = activity_dir(cfg) / f"{symbol}_{day}.parquet"
    if p.exists():
        return pl.read_parquet(p).to_dicts()[0]
    fr = event_frame(cfg, day, symbol)
    events = int(len(fr["ts"]))
    trades = int(fr["cum_trades"][-1]) if events else 0
    ts = fr["tradable_s"]
    row = {
        "date": day,
        "symbol": symbol,
        "events": events,
        "trades": trades,
        "tradable_s": ts,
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


def params_hash(scales: dict = None, lags=ACF_LAGS, span: int = EWMA_SPAN,
                tod_bucket_ns: int = TOD_BUCKET_NS) -> str:
    payload = {
        "scales": scales or SCALES,
        "lags": list(lags),
        "span": span,
        "tod_bucket_ns": tod_bucket_ns,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()[:12]


def thresh_hash(thresh: dict, warmup: bool = False, scales: dict = None,
                lags=ACF_LAGS, tod_bucket_ns: int = TOD_BUCKET_NS) -> str:
    """Hash of the exact per-day window sizes: fixed N/K come from the whole
    period, adaptive from previous days -> the cache file must depend on it."""
    payload = {
        "thresh": {f"{c}|{m}": by_scale for (c, m), by_scale in thresh.items()},
        "warmup": bool(warmup),
        "scales": scales or SCALES,
        "lags": list(lags),
        "tod_bucket_ns": tod_bucket_ns,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()[:10]


def stats_dir(cfg: MMConfig, phash: str | None = None) -> Path:
    return cfg.cache / "clocks" / (phash or params_hash())


# ---------------------------------------------------------------- window stats

def window_index(c: np.ndarray, W) -> np.ndarray:
    """j(i) = last index with c_j <= c_i - W  (-1 when none)."""
    return np.searchsorted(c, c - W, "right") - 1


def _pair_sums(x: np.ndarray, y: np.ndarray, m: np.ndarray) -> dict:
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "sx": 0.0, "sy": 0.0, "sx2": 0.0, "sy2": 0.0, "sxy": 0.0}
    xv, yv = x[m], y[m]
    return {
        "n": n,
        "sx": float(xv.sum()), "sy": float(yv.sum()),
        "sx2": float((xv * xv).sum()), "sy2": float((yv * yv).sum()),
        "sxy": float((xv * yv).sum()),
    }


def _empty_sums(n_tod: int = N_TOD) -> dict:
    return {c: 0.0 for c in _SUM_COLS} | {
        "tod_n": [0] * n_tod,
        "tod_sabs": [0.0] * n_tod,
        "tod_sr2": [0.0] * n_tod,
    }


def window_stats(fr: dict, c: np.ndarray, W, lags=ACF_LAGS,
                 tod_bucket_ns: int = TOD_BUCKET_NS) -> dict:
    """Sufficient statistics of rolling windows of clock-coordinate width W.

    A window ending at event i starts at j(i); it is valid iff j >= 0, both
    endpoints carry a valid book and the same segment id (windows never cross
    segment/day boundaries; the first W of each segment is warm-up).
    """
    n = len(fr["ts"])
    nb = int(DAY_NS // tod_bucket_ns)
    out = _empty_sums(nb)
    if n == 0:
        return out

    j = window_index(c, W)
    jc = np.clip(j, 0, n - 1)
    win_ok = (j >= 0) & (fr["seg"][jc] == fr["seg"]) & fr["valid"] & fr["valid"][jc]

    mid = fr["mid"]
    r = mid - mid[jc]
    dur = (fr["ts"] - fr["ts"][jc]) / NS_PER_S
    nev = (np.arange(n, dtype=np.int64) - j).astype("float64")
    ntr = (fr["cum_trades"] - fr["cum_trades"][jc]).astype("float64")

    m = win_ok
    nv = int(m.sum())
    out["n"] = nv
    if nv:
        rv = r[m]
        out["s_r"] = float(rv.sum())
        out["s_r2"] = float((rv * rv).sum())
        out["s_r3"] = float((rv**3).sum())
        out["s_r4"] = float((rv**4).sum())
        out["s_absr"] = float(np.abs(rv).sum())
        out["n_zero"] = int((rv == 0).sum())
        for key, arr in (("dur", dur), ("nev", nev), ("ntr", ntr)):
            a = arr[m]
            out[f"s_{key}"] = float(a.sum())
            out[f"s_{key}2"] = float((a * a).sum())

        # time-of-day buckets (MSK) of the window-ending event
        b = ((fr["ts"] + MSK_OFFSET_NS) % DAY_NS) // tod_bucket_ns
        out["tod_n"] = np.bincount(b[m], minlength=nb).astype(np.int64).tolist()
        out["tod_sabs"] = np.bincount(b[m], weights=np.abs(rv), minlength=nb).tolist()
        out["tod_sr2"] = np.bincount(b[m], weights=rv * rv, minlength=nb).tolist()

    r2 = r * r
    for k in lags:
        jk = window_index(c, k * W)
        jkc = np.clip(jk, 0, n - 1)
        okk = win_ok & (jk >= 0) & win_ok[jkc] & (fr["seg"][jkc] == fr["seg"])
        ps = _pair_sums(r2, r2[jkc], okk)
        for s, v in ps.items():
            out[f"r2k{k}_{s}"] = v
        if k == 1:
            ps1 = _pair_sums(r, r[jkc], okk)
            for s, v in ps1.items():
                out[f"r1_{s}"] = v
    if 1 not in lags:
        jk = window_index(c, W)
        jkc = np.clip(jk, 0, n - 1)
        okk = win_ok & (jk >= 0) & win_ok[jkc] & (fr["seg"][jkc] == fr["seg"])
        ps1 = _pair_sums(r, r[jkc], okk)
        for s, v in ps1.items():
            out[f"r1_{s}"] = v
    return out


def clock_coord(fr: dict, clock: str):
    """(coordinate array, coordinate kind) for the given clock."""
    if clock == "time":
        return fr["ts"], "ns"
    if clock == "events":
        return np.arange(len(fr["ts"]), dtype=np.int64), "count"
    if clock == "trades":
        return fr["cum_trades"].astype(np.int64), "count"
    raise ValueError(f"unknown clock {clock!r}")


def run_symbol_day(cfg: MMConfig, day: str, symbol: str, thresh: dict,
                   scales: dict = None, lags=ACF_LAGS,
                   phash: str | None = None, warmup: bool = False,
                   tod_bucket_ns: int = TOD_BUCKET_NS,
                   verbose: bool = True) -> Path:
    """Compute (or reuse cached) day stats; returns the parquet path.

    ``thresh``: {(clock, mode): {scale_name: W}} for the count clocks, e.g.
    {("events", "fixed"): {"1s": 500, ...}, ("trades", "adaptive"): {...}}.
    The time clock always uses W = Δ ns. Cached under
    cfg.cache/"clocks"/<phash>/<symbol>_<date>_<thash>.parquet where ``thash``
    covers the exact per-day thresh map + warmup (fixed N/K depend on the
    whole period, adaptive on previous days); existing files are skipped.
    """
    scales = scales or SCALES
    thash = thresh_hash(thresh, warmup, scales, lags, tod_bucket_ns)
    d = stats_dir(cfg, phash)
    out = d / f"{symbol}_{day}_{thash}.parquet"
    if out.exists():
        return out
    t0 = time.monotonic()
    fr = event_frame(cfg, day, symbol)
    rows = []
    for sname, dt_ns in scales.items():
        specs = [("time", "fixed", dt_ns)]
        for (clock, mode), by_scale in sorted(thresh.items()):
            if sname in by_scale:
                specs.append((clock, mode, int(by_scale[sname])))
        for clock, mode, W in specs:
            c, _ = clock_coord(fr, clock)
            st = window_stats(fr, c, W, lags, tod_bucket_ns=tod_bucket_ns)
            rows.append({
                "symbol": symbol, "date": day, "clock": clock,
                "scale": sname, "mode": mode, "W": int(W),
                "clamped": bool(clock != "time" and W <= 1),
                "warmup": bool(warmup and mode == "adaptive"),
                **st,
            })
    d.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_parquet(out)
    if verbose:
        print(f"[clocks] {symbol} {day}: {len(fr['ts'])} events, "
              f"{len(rows)} rows in {time.monotonic() - t0:.1f}s -> {out.name}")
    return out


# ---------------------------------------------------------------- combine

def _corr(n, sx, sy, sx2, sy2, sxy):
    den = (n * sx2 - sx * sx) * (n * sy2 - sy * sy)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((n > 1) & (den > 0),
                        (n * sxy - sx * sy) / np.sqrt(np.maximum(den, 1e-300)),
                        np.nan)


def _cv(sx, sx2, n):
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sx / n
        var = sx2 / n - mean * mean
        return np.where((n > 0) & (mean != 0),
                        np.sqrt(np.maximum(var, 0)) / np.abs(mean), np.nan)


def combine(stats_df: pl.DataFrame, by: list[str] | str,
            lags=ACF_LAGS, tod_min_n: int = TOD_MIN_N,
            tod_bucket_ns: int = TOD_BUCKET_NS):
    """Pool sufficient statistics into summary + time-of-day tables.

    ``by``: grouping columns (e.g. ["family", "clock", "scale", "mode"]).
    Returns (summary_df, tod_df).
    """
    if isinstance(by, str):
        by = [by]
    gkeys = by if by else ["_all_"]
    if not by:
        stats_df = stats_df.with_columns(pl.lit(1).alias("_all_"))
    nb = int(DAY_NS // tod_bucket_ns)
    # list columns: element-wise sum across rows
    g = stats_df.group_by(gkeys).agg(
        [pl.col(c).sum() for c in _SUM_COLS if c in stats_df.columns]
        + [
            pl.concat_list(
                pl.col(tc).list.get(i).sum() for i in range(nb)
            ).alias(tc)
            for tc in ("tod_n", "tod_sabs", "tod_sr2") if tc in stats_df.columns
        ]
    )

    n = g["n"].to_numpy().astype("float64")
    with np.errstate(invalid="ignore", divide="ignore"):
        s_r = g["s_r"].to_numpy()
        e1 = s_r / np.maximum(n, 1)
        e2 = g["s_r2"].to_numpy() / np.maximum(n, 1)
        e3 = g["s_r3"].to_numpy() / np.maximum(n, 1)
        e4 = g["s_r4"].to_numpy() / np.maximum(n, 1)
        var = e2 - e1**2
        m4 = e4 - 4 * e1 * e3 + 6 * e1**2 * e2 - 3 * e1**4
        ex_kurt = np.where(var > 0, m4 / var**2 - 3.0, np.nan)

    out = {
        "n_windows": n.astype(np.int64),
        "mean_r": e1,
        "std_r": np.sqrt(np.maximum(var, 0)),
        "excess_kurtosis": ex_kurt,
        "zero_share": g["n_zero"].to_numpy() / np.maximum(n, 1),
        "mean_dur_s": g["s_dur"].to_numpy() / np.maximum(n, 1),
        "cv_dur": _cv(g["s_dur"].to_numpy(), g["s_dur2"].to_numpy(), n),
        "mean_n_events": g["s_nev"].to_numpy() / np.maximum(n, 1),
        "cv_n_events": _cv(g["s_nev"].to_numpy(), g["s_nev2"].to_numpy(), n),
        "mean_n_trades": g["s_ntr"].to_numpy() / np.maximum(n, 1),
        "cv_n_trades": _cv(g["s_ntr"].to_numpy(), g["s_ntr2"].to_numpy(), n),
        "acf_r_1": _corr(g["r1_n"].to_numpy(), g["r1_sx"].to_numpy(),
                         g["r1_sy"].to_numpy(), g["r1_sx2"].to_numpy(),
                         g["r1_sy2"].to_numpy(), g["r1_sxy"].to_numpy()),
    }
    cv_nev = out["cv_n_events"]
    cv_ntr = out["cv_n_trades"]
    out["pred_excess_kurt_events"] = 3.0 * cv_nev**2
    out["pred_excess_kurt_trades"] = 3.0 * cv_ntr**2
    for k in lags:
        pre = f"r2k{k}_"
        out[f"acf_r2_{k}"] = _corr(
            g[f"{pre}n"].to_numpy(), g[f"{pre}sx"].to_numpy(),
            g[f"{pre}sy"].to_numpy(), g[f"{pre}sx2"].to_numpy(),
            g[f"{pre}sy2"].to_numpy(), g[f"{pre}sxy"].to_numpy())

    summary = g.select(gkeys).with_columns(**out)
    if not by:
        summary = summary.drop("_all_")

    # --- time-of-day table ---
    tod_rows = []
    for row in g.iter_rows(named=True):
        tn = np.asarray(row["tod_n"], dtype="float64")
        sa = np.asarray(row["tod_sabs"], dtype="float64")
        mean_abs = sa / np.maximum(tn, 1)
        overall = sa.sum() / max(tn.sum(), 1)
        good = tn >= tod_min_n
        tod_cv = float(np.std(mean_abs[good]) / np.mean(mean_abs[good])) \
            if good.sum() >= 2 and np.mean(mean_abs[good]) != 0 else np.nan
        for b in range(nb):
            tod_rows.append({
                **{k: row[k] for k in by},
                "bucket": b,
                "n": int(tn[b]),
                "mean_abs_r": float(mean_abs[b]) if tn[b] > 0 else np.nan,
                "rel_abs_r": float(mean_abs[b] / overall) if tn[b] > 0 and overall else np.nan,
                "tod_cv": tod_cv,
            })
    tod = pl.DataFrame(tod_rows) if tod_rows else pl.DataFrame()
    # tod_cv as a scalar on the summary too
    if tod.height:
        if by:
            cv_tbl = tod.group_by(by).agg(pl.col("tod_cv").first())
            summary = summary.join(cv_tbl, on=by, how="left")
        else:
            summary = summary.with_columns(
                pl.lit(tod["tod_cv"][0]).alias("tod_cv"))
    return summary, tod
