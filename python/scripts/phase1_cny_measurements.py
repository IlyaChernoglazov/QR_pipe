"""Phase-1 measurement foundations on raw_events + top_of_book (raw path).

Per ROADMAP.md Phase 1 for the CNY universe. Runs while bar=event features
are not yet built: reads raw_events (action==2 -> trades) and top_of_book
(tradable==True -> session, mid) directly from the store.

Outputs per (market, symbol, day): JSON summary + PNG plots under
$QR_PHASE1_OUT (default C:/QR_pipe/store/research/vol/EXP-20261207-001/).

Measurements
  1. Signature plot:  RV(dt)/s vs sampling interval dt on mid.
  2. Clock diagnostics: excess kurtosis + ACF of r^2 in trade clock vs
     1-second clock; variance-per-trade TOD profile.
  3. Pulsar epoch-folding: chi2 fold-scan over periods on minute-level
     |r| and trade-count series (session-clock indices only), iterative
     subtract+rescan, Bonferroni threshold, permutation null on the
     strongest period (vol is AR(1) -> chi2 null is optimistic).
  4. Volume stylized facts: count~AR(1)?, convexity volume-vs-count,
     volume mean reversion, |r|~volume contemporaneous link.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

STORE = Path(r"C:/QR_pipe/store")
OUT = Path(os.environ.get("QR_PHASE1_OUT",
                          r"C:/QR_pipe/store/research/vol/EXP-20261207-001"))
PXL = 1e-8  # price scale (raw int64 -> price)

DAYS = ["2025-10-21", "2025-10-22"]
UNIVERSE = [
    ("fx", "CNYRUB_TOM"),
    ("fx", "CNY000000TOD"),
    ("futures", "CRZ5"),
    ("futures", "CNYRUBF"),
]

SIG_DTS_S = [0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600]
ACF_LAGS = list(range(1, 51))
P_MAX_MIN = 120      # epoch-folding: periods up to 2h in minutes
P_ITER = 6           # periods to extract iteratively
N_PERM = 200         # permutation null for top period
N_WORKERS = min(8, (os.cpu_count() or 4))


# ---------------------------------------------------------------- loaders

def load_trades(market: str, day: str, symbol: str) -> pl.DataFrame:
    p = STORE / "raw_events" / f"market={market}" / f"date={day}" / "part-0.parquet"
    df = (
        pl.scan_parquet(p)
        .filter((pl.col("symbol") == symbol) & (pl.col("action") == 2))
        .select("ts_ns", "trade_id", "trade_price", "volume", "side")
        .collect(engine="in-memory")
        .sort("ts_ns")
    )
    # one row per trade_id: same price both sides; sum volume across fills
    return (
        df.group_by("trade_id", maintain_order=True)
        .agg(
            pl.col("ts_ns").first(),
            (pl.col("trade_price").first() * PXL).alias("px"),
            pl.col("volume").sum().alias("qty"),
            pl.col("side").first().alias("side"),
        )
        .sort("ts_ns")
    )


def run_day(market: str, symbol: str, day: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Single parquet read of both files (the heavy I/O part)."""
    return load_trades(market, day, symbol), load_tob(market, day, symbol)


def load_tob(market: str, day: str, symbol: str) -> pl.DataFrame:
    p = STORE / "top_of_book" / f"market={market}" / f"date={day}" / "part-0.parquet"
    return (
        pl.scan_parquet(p)
        .filter((pl.col("symbol") == symbol) & pl.col("tradable"))
        .select("ts_ns", "bid_px", "ask_px", "bid_qty", "ask_qty", "phase")
        .collect(engine="in-memory")
        .sort("ts_ns")
        .with_columns(
            ((pl.col("bid_px") + pl.col("ask_px")) / 2 * PXL).alias("mid"),
            ((pl.col("ask_px") - pl.col("bid_px")) * PXL).alias("spread"),
        )
        .drop_nulls("mid")
    )


def ts_ns_to_sec(s: pl.Series) -> np.ndarray:
    return s.dt.epoch("ns").to_numpy() / 1e9


# ------------------------------------------------------- 1. signature plot

def signature_plot(t_sec: np.ndarray, mid: np.ndarray) -> dict:
    """RV per second vs sampling interval (mid, tradable tape only)."""
    logm = np.log(mid)
    out = {"dt_s": [], "rv_per_s": [], "n_rets": []}
    span = t_sec[-1] - t_sec[0]
    for dt in SIG_DTS_S:
        # bin index of each mid observation; take last mid per bin
        b = np.floor(t_sec / dt).astype(np.int64)
        # last observation per bin
        idx = np.flatnonzero(np.diff(b)) + 1
        idx = np.r_[0, idx]
        r = np.diff(logm[idx])
        out["dt_s"].append(dt)
        out["rv_per_s"].append(float(np.sum(r**2) / span) if len(r) else np.nan)
        out["n_rets"].append(len(r))
    return out


# ----------------------------------------------------- 2. clock diagnostics

def acf(x: np.ndarray, lags: list[int]) -> list[float]:
    x = x - x.mean()
    d = x @ x
    return [float((x[:-k] @ x[k:]) / d) if d > 0 else np.nan for k in lags]


def clock_diag(trades: pl.DataFrame, tob: pl.DataFrame) -> dict:
    tq = ts_ns_to_sec(trades["ts_ns"])
    px = trades["px"].to_numpy()
    r_trade = np.diff(np.log(px))

    t_mid = ts_ns_to_sec(tob["ts_ns"])
    mid = tob["mid"].to_numpy()
    b1 = np.floor(t_mid).astype(np.int64)
    idx = np.flatnonzero(np.diff(b1)) + 1
    idx = np.r_[0, idx]
    r_1s = np.diff(np.log(mid[idx]))

    kt = float(pl.Series(r_trade).kurtosis(fisher=True) or np.nan) if len(r_trade) > 8 else np.nan
    ks = float(pl.Series(r_1s).kurtosis(fisher=True) or np.nan) if len(r_1s) > 8 else np.nan
    return {
        "n_trades": len(tq),
        "n_rets_1s": int(len(r_1s)),
        "mean_intertrade_s": float(np.diff(tq).mean()) if len(tq) > 1 else np.nan,
        "zero_share_trade": float((r_trade == 0).mean()) if len(r_trade) else np.nan,
        "zero_share_1s": float((r_1s == 0).mean()) if len(r_1s) else np.nan,
        "kurtosis_trade_clock": kt,
        "kurtosis_1s_clock": ks,
        "acf_r2_trade": acf(r_trade**2, ACF_LAGS) if len(r_trade) > 60 else [],
        "acf_r2_1s": acf(r_1s**2, ACF_LAGS) if len(r_1s) > 60 else [],
    }


# ------------------------------------------------------ 3. epoch folding

def minute_series(trades: pl.DataFrame, tob: pl.DataFrame, day: str):
    """Minute-level |r| (mid) and trade-count series within session clock."""
    t_mid = ts_ns_to_sec(tob["ts_ns"])
    mid = tob["mid"].to_numpy()
    # first minute anchor = session open of the first tradable obs
    anchor = t_mid[0]
    min_idx_mid = np.floor((t_mid - anchor) / 60).astype(np.int64)
    # last mid per minute
    idx = np.flatnonzero(np.diff(min_idx_mid)) + 1
    idx = np.r_[0, idx]
    minute_pos = min_idx_mid[idx]
    logm = np.log(mid[idx])
    r_min = np.diff(logm)  # minute log-returns

    t_tr = ts_ns_to_sec(trades["ts_ns"])
    min_idx_tr = np.floor((t_tr - anchor) / 60).astype(np.int64)
    n_minutes = int(min_idx_mid.max()) + 1
    counts = np.bincount(min_idx_tr, minlength=n_minutes).astype(float)
    vols = np.bincount(
        min_idx_tr, weights=trades["qty"].to_numpy(), minlength=n_minutes
    )
    # align |r| to minute index of the END of the interval
    abs_r = np.zeros(n_minutes)
    abs_r[minute_pos[1:]] = np.abs(r_min)
    return abs_r, counts, vols, anchor


def fold_scan(x: np.ndarray, p_max: int) -> tuple[np.ndarray, np.ndarray]:
    """T(P) = sum_bins (mean_b - grand)^2 / (s2/K_b), P = 2..p_max."""
    n = len(x)
    grand = x.mean()
    s2 = x.var(ddof=1)
    periods = np.arange(2, p_max + 1)
    tstat = np.empty(len(periods))
    idx = np.arange(n)
    for k, p in enumerate(periods):
        phase = idx % p
        cnt = np.bincount(phase, minlength=p)
        ssum = np.bincount(phase, weights=x, minlength=p)
        prof = ssum / np.maximum(cnt, 1)
        tstat[k] = np.sum(cnt * (prof - grand) ** 2) / s2
    return periods, tstat


def epoch_fold(x: np.ndarray, p_max: int, n_iter: int, alpha: float = 0.05):
    """Iterative strongest-period extraction; returns list of dicts."""
    from scipy.stats import chi2

    res = []
    resid = x.copy().astype(float)
    n_tests = p_max - 1
    for _ in range(n_iter):
        periods, tstat = fold_scan(resid, p_max)
        k = int(np.argmax(tstat))
        p = int(periods[k])
        df_eff = p - 1
        for done in res:  # gcd dof correction (article)
            g = np.gcd(p, done["period"])
            df_eff -= (g - 1)
        thresh = chi2.ppf(1 - alpha / n_tests, max(df_eff, 1))
        if tstat[k] <= thresh:
            break
        # extract profile and subtract
        phase = np.arange(len(resid)) % p
        cnt = np.bincount(phase, minlength=p)
        prof = np.bincount(phase, weights=resid, minlength=p) / np.maximum(cnt, 1)
        res.append({
            "period_min": p,
            "t_stat": float(tstat[k]),
            "dof_eff": int(max(df_eff, 1)),
            "threshold": float(thresh),
            "profile": prof.tolist(),
        })
        resid = resid - prof[phase]
    return res, resid


def perm_null_tstat(x: np.ndarray, p: int, n_perm: int, seed: int = 7) -> float:
    """Block-permutation null (circular shift) for T at period p."""
    rng = np.random.default_rng(seed)
    grand = x.mean()
    s2 = x.var(ddof=1)
    idx = np.arange(len(x))
    phase = idx % p
    cnt = np.bincount(phase, minlength=p)
    ts = []
    for _ in range(n_perm):
        xs = np.roll(x, rng.integers(1, len(x)))
        prof = np.bincount(phase, weights=xs, minlength=p) / cnt
        ts.append(float(np.sum(cnt * (prof - grand) ** 2) / s2))
    return float(np.quantile(ts, 0.95))


# ------------------------------------------------------- 4. volume facts

def volume_facts(counts: np.ndarray, vols: np.ndarray, abs_r: np.ndarray) -> dict:
    nz = counts > 0
    c, v, a = counts[nz], vols[nz], abs_r[nz]
    dc = np.diff(v)
    return {
        "mean_count_min": float(c.mean()),
        "mean_vol_min": float(v.mean()),
        "acf_count_lag1": acf(c, [1])[0],
        "acf_vol_lag1": acf(v, [1])[0],
        "corr_dvol_reversion": float(np.corrcoef(dc[:-1], dc[1:])[0, 1]),
        "corr_vol_count": float(np.corrcoef(v, c)[0, 1]),
        "corr_absr_vol": float(np.corrcoef(a, v)[0, 1]),
        "convexity_vol_by_count_decile": [
            float(v[(c >= lo) & (c < hi)].mean()) if ((c >= lo) & (c < hi)).any() else None
            for lo, hi in zip(
                np.quantile(c, np.linspace(0, 0.9, 10)),
                np.r_[np.quantile(c, np.linspace(0.1, 0.9, 9)), c.max() + 1],
            )
        ],
    }


# -------------------------------------------------------------------- main

def run_one(args: tuple[str, str, str]) -> dict | None:
    market, symbol, day = args
    t0 = time.time()
    trades, tob = run_day(market, symbol, day)
    if len(trades) < 100 or len(tob) < 100:
        return {"market": market, "symbol": symbol, "date": day,
                "status": "INVALID", "n_trades": len(trades), "n_tob": len(tob)}

    t_mid = ts_ns_to_sec(tob["ts_ns"])
    mid = tob["mid"].to_numpy()
    sig = signature_plot(t_mid, mid)
    cd = clock_diag(trades, tob)
    abs_r, counts, vols, anchor = minute_series(trades, tob, day)

    folds_r, resid_r = epoch_fold(abs_r, P_MAX_MIN, P_ITER)
    folds_n, resid_n = epoch_fold(counts, P_MAX_MIN, P_ITER)
    # permutation null always computed at the raw argmax — tells whether a
    # sub-Bonferroni peak is still above what a no-seasonality series gives
    scan_info = {}
    for tag, x in (("absr", abs_r), ("count", counts)):
        periods, tstat = fold_scan(x, P_MAX_MIN)
        k = int(np.argmax(tstat))
        scan_info[tag] = {
            "argmax_P": int(periods[k]),
            "t_max": float(tstat[k]),
            "perm_null95": perm_null_tstat(x, int(periods[k]), N_PERM),
        }

    vf = volume_facts(counts, vols, abs_r)

    # ---- plots
    od = OUT / f"{market}_{symbol}_{day}"
    od.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    ax = axes[0, 0]
    ax.plot(sig["dt_s"], sig["rv_per_s"], "o-")
    ax.set_xscale("log"); ax.set_xlabel("dt (s)"); ax.set_ylabel("RV/s")
    ax.set_title("signature plot")
    ax = axes[0, 1]
    if cd["acf_r2_trade"]:
        ax.plot(ACF_LAGS, cd["acf_r2_trade"], label="trade clock")
    if cd["acf_r2_1s"]:
        ax.plot(ACF_LAGS, cd["acf_r2_1s"], label="1s clock")
    ax.set_title("ACF r^2"); ax.legend(); ax.set_xlabel("lag")
    ax = axes[0, 2]
    ax.plot(abs_r); ax.set_title("minute |r|"); ax.set_xlabel("session minute")
    ax = axes[1, 0]
    ax.plot(counts); ax.set_title("trades/min"); ax.set_xlabel("session minute")
    ax = axes[1, 1]
    for f in folds_r[:4]:
        ax.plot(f["profile"], label=f"P={f['period_min']}m")
    ax.set_title("|r| fold profiles"); ax.legend(fontsize=7)
    ax = axes[1, 2]
    nz = counts > 0
    ax.scatter(counts[nz], vols[nz], s=4, alpha=0.4)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title("volume vs count"); ax.set_xlabel("count"); ax.set_ylabel("vol")
    fig.suptitle(f"{market} {symbol} {day}")
    fig.tight_layout()
    fig.savefig(od / "phase1.png", dpi=110)
    plt.close(fig)

    return {
        "_elapsed_s": round(time.time() - t0, 1),
        "market": market, "symbol": symbol, "date": day, "status": "PASS",
        "n_trades": int(len(trades)),
        "n_tob_updates": int(len(tob)),
        "session_s": float(t_mid[-1] - t_mid[0]),
        "signature": sig,
        "clock": cd,
        "epoch_folds_absr": [{k: v for k, v in f.items() if k != "profile"} for f in folds_r],
        "epoch_folds_count": [{k: v for k, v in f.items() if k != "profile"} for f in folds_n],
        "fold_scan_argmax": scan_info,
        "volume_facts": vf,
        "plot": str(od / "phase1.png"),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s, d) for m, s in UNIVERSE for d in DAYS]
    print(f"[phase1] {len(jobs)} jobs on {N_WORKERS} workers -> {OUT}", flush=True)
    allres = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        futs = {ex.submit(run_one, j): i for i, j in enumerate(jobs)}
        for fut in as_completed(futs):
            i = futs[fut]
            m, s, d = jobs[i]
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                r = {"market": m, "symbol": s, "date": d,
                     "status": "ERROR", "error": repr(e)}
            allres[i] = r
            print(f"[done {m}/{s} {d}] {r['status']} "
                  f"trades={r.get('n_trades')} in {r.get('_elapsed_s', '?')}s",
                  flush=True)
            print("  kurt trade/1s:",
                  (r.get("clock") or {}).get("kurtosis_trade_clock"),
                  (r.get("clock") or {}).get("kurtosis_1s_clock"), flush=True)
            print("  folds |r|:", r.get("epoch_folds_absr"),
                  " counts:", r.get("epoch_folds_count"), flush=True)
    (OUT / "phase1_results.json").write_text(
        json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[phase1] done ->", OUT / "phase1_results.json", flush=True)


if __name__ == "__main__":
    main()
