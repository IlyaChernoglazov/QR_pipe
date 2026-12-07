"""Phase-3 intensity probe on CNY symbol-days (EXP-20261207-002).

Per symbol-day: collapse identical-ts fills -> marked Hawkes (double-exp)
windowed MLE -> per-window tau-residual diagnostics -> branching-ratio
path over the session. Parallel over symbol-days (ProcessPoolExecutor).

Artifacts -> C:/QR_pipe/store/research/vol/EXP-20261207-002/
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qr_pipe.mm import intensity as I
from qr_pipe.mm.config import MMConfig
from qr_pipe.mm.data import load_raw_tape
from qr_pipe.mm.tape import TRADE

OUT = Path(r"C:\QR_pipe\store\research\vol\EXP-20261207-002")
JOBS = [("fx", "CNYRUB_TOM"), ("fx", "CNY000000TOD"),
        ("futures", "CNYRUBF"), ("futures", "CRZ5")]
DATES = ["2025-10-21", "2025-10-22"]
WINDOW_S = 1800.0


def run_one(job):
    market, symbol, day = job
    try:
        tape = load_raw_tape(MMConfig(market=market), day, symbol)
    except Exception as e:
        return {"symbol": symbol, "day": day, "error": repr(e)}
    tk = I.taker_rows(tape)
    # mark = number of matches sharing one ts (aggressor sweep size)
    uts, nfills, vols = I.collapse_events(tape.ts[tk], tape.volume[tk])
    t = I.event_seconds(uts)
    if len(t) < 500:
        return {"symbol": symbol, "day": day, "error": f"only {len(t)} events"}

    h = I.hawkes_fit(t, nfills, window_s=WINDOW_S, n_starts=4, seed=0)

    # per-window tau with own params
    edges = np.arange(0.0, t[-1] + WINDOW_S, WINDOW_S)
    ks, pvals = [], []
    for w, f in enumerate(h["windows"]):
        lo = np.searchsorted(t, edges[w])
        hi = np.searchsorted(t, edges[w + 1])
        if hi - lo < 50:
            continue
        tw = t[lo:hi] - t[lo]
        r = I.hawkes_tau(tw, f["mu"], f["a1"], f["b1"], f["a2"], f["b2"],
                         nfills[lo:hi])
        ks.append(r["tau"]["ks_stat"])
        pvals.append(r["tau"]["ks_pvalue"])

    # baseline: constant-poisson tau on collapsed events
    p = I.poisson_fit(t)

    # session clock for the branching path (UTC hour of window mid)
    t0_utc = uts[0] / 1e9
    hour = [(t0_utc + (f_i + 0.5) * WINDOW_S) / 3600 % 24
            for f_i in range(len(h["windows"]))]
    res = {
        "symbol": symbol, "day": day, "market": market,
        "n_trades_taker": int(len(tk)),
        "n_events": int(len(t)), "mean_mark": float(nfills.mean()),
        "n_windows": len(h["windows"]),
        "poisson_ks": p["tau"]["ks_stat"],
        "hawkes_ks_median": float(np.median(ks)),
        "hawkes_tau_pass01": float(np.mean(np.array(pvals) > 0.01)),
        "branching_med": h["median"]["branching"],
        "mu_med": h["median"]["mu"],
        "half_life_fast_ms": 1e3 * np.log(2) / h["median"]["b1"],
        "half_life_slow_ms": 1e3 * np.log(2) / h["median"]["b2"],
        "windows": [{k: f[k] for k in
                     ("n_events", "mu", "a1", "b1", "a2", "b2",
                      "branching", "loglik")} for f in h["windows"]],
        "hour_utc": hour,
    }
    # branching path plot
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    br = [f["branching"] for f in h["windows"]]
    ax[0].plot(hour, br, ".-")
    ax[0].axhline(1, color="r", ls="--", lw=0.8)
    ax[0].set_ylabel("branching ratio")
    ax[0].set_title(f"{symbol} {day}")
    ax[1].plot(hour, [f["mu"] for f in h["windows"]], ".-", color="g")
    ax[1].set_ylabel("mu (events/s)")
    ax[1].set_xlabel("UTC hour")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"hawkes_path_{symbol}_{day}.png", dpi=110)
    plt.close(fig)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s, d) for m, s in JOBS for d in DATES]
    t0 = time.time()
    results = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for i, r in enumerate(ex.map(run_one, jobs), 1):
            tag = f"{r.get('symbol')} {r.get('day')}"
            if "error" in r:
                print(f"[{i}/{len(jobs)}] {tag} ERROR {r['error']}", flush=True)
            else:
                print(f"[{i}/{len(jobs)}] {tag} n={r['n_events']} "
                      f"br_med={r['branching_med']:.3f} "
                      f"KS {r['poisson_ks']:.2f}->{r['hawkes_ks_median']:.2f}",
                      flush=True)
            results.append(r)
    (OUT / "phase3_results.json").write_text(
        json.dumps(results, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
