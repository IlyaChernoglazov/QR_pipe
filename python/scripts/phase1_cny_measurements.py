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


# --- measurement functions live in qr_pipe.mm.measure (canonical home; ---
# --- used by vol/01_measurements.ipynb and reusable on the other PC) ---

from qr_pipe.mm.measure import (  # noqa: E402
    acf, clock_diag, epoch_fold, fold_scan, load_tob, load_trades,
    minute_series, perm_null_tstat, signature_plot, ts_ns_to_sec,
    volume_facts,
)


def run_day(market: str, symbol: str, day: str):
    return load_trades(STORE, market, day, symbol), load_tob(STORE, market, day, symbol)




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
