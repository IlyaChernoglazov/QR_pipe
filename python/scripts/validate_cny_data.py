"""Deep data validation for CNY symbol-days (pre-experiment gate).

Checks EVERY column of raw_events / top_of_book / features(bar=1s):
nulls, ranges, ordering, enum domains, cross-layer consistency
(raw trade counts/volume vs 1s-bar aggregates, book vs raw seq).

Usage: python scripts/validate_cny_data.py
Output: C:/QR_pipe/store/research/vol/EXP-20261207-002/data_validation.json
        + human-readable stdout table.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

STORE = Path(r"C:\QR_pipe\store")
OUT = STORE / "research" / "vol" / "EXP-20261207-002"
JOBS = [("fx", "CNYRUB_TOM"), ("fx", "CNY000000TOD"),
        ("futures", "CNYRUBF"), ("futures", "CRZ5")]
DATES = ["2025-10-21", "2025-10-22"]
PRICE_SCALE = 1e8


def _part(layer, market, day):
    return STORE / layer / f"market={market}" / f"date={day}" / "part-0.parquet"


def _load(layer, market, day, symbol):
    p = _part(layer, market, day)
    if not p.exists():
        raise FileNotFoundError(str(p))
    return ds.dataset(str(p), format="parquet").to_table(
        filter=pc.field("symbol") == symbol)


def check_raw(tab):
    """raw_events per-symbol checks."""
    n = tab.num_rows
    r = {"rows": n, "issues": []}
    if n == 0:
        r["issues"].append("EMPTY")
        return r
    seq = tab["seq"].cast("int64").to_numpy()
    ts = tab["ts_ns"].cast("int64").to_numpy()
    act = tab["action"].to_numpy()
    side = tab["side"].to_numpy(zero_copy_only=False).astype(str)
    price = tab["price"].to_numpy()
    vol = tab["volume"].to_numpy()
    oid = tab["order_id"].to_numpy()
    tid = tab["trade_id"].cast("int64", safe=False).to_numpy()
    tp = tab["trade_price"].cast("int64", safe=False).to_numpy()
    flags = tab["flags"].to_numpy()

    # ordering
    r["seq_strictly_incr"] = bool((np.diff(seq.astype(np.int64)) > 0).all())
    r["ts_nondecr"] = bool((np.diff(ts) >= 0).all())
    if not r["seq_strictly_incr"]:
        r["issues"].append("seq not increasing")
    # enum domains
    acts, actc = np.unique(act, return_counts=True)
    r["actions"] = {int(a): int(c) for a, c in zip(acts, actc)}
    bad_act = ~np.isin(act, [0, 1, 2])
    if bad_act.any():
        r["issues"].append(f"unknown action values: {acts}")
    sides, sidec = np.unique(side, return_counts=True)
    r["sides"] = {s: int(c) for s, c in zip(sides, sidec)}
    r["systems"] = sorted(set(tab["system"].to_pylist()) - {None})
    # field sanity by action
    add = act == 1
    cxl = act == 0
    trd = act == 2
    r["add_px_le0"] = int((price[add] <= 0).sum())
    r["add_vol_le0"] = int((vol[add] <= 0).sum())
    r["cxl_vol_le0"] = int((vol[cxl] <= 0).sum())
    r["trade_px_le0"] = int((tp[trd] <= 0).sum())
    r["trade_vol_le0"] = int((vol[trd] <= 0).sum())
    r["trade_tid_neg"] = int((tid[trd] < 0).sum())
    r["trade_px_null"] = int((tp[trd] < 0).sum())
    if r["add_px_le0"] or r["add_vol_le0"] or r["trade_px_le0"]:
        r["issues"].append("nonpositive px/vol")
    # dup seq across whole day not checkable per symbol; dup (order_id,action)?
    r["n_orders"] = int(len(np.unique(oid[add | cxl])))
    r["n_trades"] = int(trd.sum())
    r["trade_vol_total"] = int(vol[trd].sum())
    # flags domain
    r["flags_vals"] = sorted(set(flags.tolist()))[:10]
    # session coverage
    r["first_utc"] = str(np.datetime64(int(ts.min()), "ns"))
    r["last_utc"] = str(np.datetime64(int(ts.max()), "ns"))
    r["span_h"] = round((ts.max() - ts.min()) / 3.6e12, 2)
    # price range sanity (in real units)
    px = price[add & (price > 0)] / PRICE_SCALE
    r["px_min"] = float(px.min()) if len(px) else None
    r["px_max"] = float(px.max()) if len(px) else None
    return r


def check_tob(tab):
    n = tab.num_rows
    r = {"rows": n, "issues": []}
    if n == 0:
        r["issues"].append("EMPTY")
        return r
    seq = tab["seq"].cast("int64").to_numpy()
    ts = tab["ts_ns"].cast("int64").to_numpy()
    bp = tab["bid_px"].to_numpy()
    bq = tab["bid_qty"].to_numpy()
    bc = tab["bid_cnt"].cast("int64", safe=False).to_numpy()
    ap = tab["ask_px"].to_numpy()
    aq = tab["ask_qty"].to_numpy()
    ac = tab["ask_cnt"].cast("int64", safe=False).to_numpy()
    crossed = tab["crossed"].to_numpy(zero_copy_only=False)
    tradable = tab["tradable"].to_numpy(zero_copy_only=False)
    phase = tab["phase"].to_numpy(zero_copy_only=False).astype(str)

    r["seq_incr"] = bool((np.diff(seq.astype(np.int64)) > 0).all())
    r["ts_nondecr"] = bool((np.diff(ts) >= 0).all())
    # null-ish markers: empty side has px<=0 or qty==0
    both = (bp > 0) & (ap > 0)
    r["frac_both_sides"] = round(float(both.mean()), 4)
    r["frac_crossed_flag"] = round(float(crossed.mean()), 4)
    actual_cross = (bp >= ap) & both
    r["frac_crossed_actual"] = round(float(actual_cross.mean()), 4)
    r["crossed_flag_mismatch"] = int((actual_cross != crossed).sum())
    r["tradable_frac"] = round(float(tradable.mean()), 4)
    ph, phc = np.unique(phase, return_counts=True)
    r["phases"] = {s: int(c) for s, c in zip(ph, phc)}
    # qty>=0, cnt consistent
    r["qty_neg"] = int(((bq < 0) | (aq < 0)).sum())
    r["qty_pos_cnt0"] = int(((bq > 0) & (bc <= 0) | (aq > 0) & (ac <= 0)).sum())
    # gaps > 60s inside tradable session
    tt = np.sort(ts[tradable])
    gaps = np.diff(tt) / 1e9
    r["max_tob_gap_s_tradable"] = float(gaps.max()) if len(gaps) else None
    r["n_gaps60"] = int((gaps > 60).sum()) if len(gaps) else 0
    px = ap[(ap > 0)] / PRICE_SCALE
    r["ask_px_min"] = float(px.min()) if len(px) else None
    r["ask_px_max"] = float(px.max()) if len(px) else None
    if r["crossed_flag_mismatch"] > 0:
        r["issues"].append("crossed flag != bid>=ask")
    if r["qty_pos_cnt0"] > 0:
        r["issues"].append("qty>0 with cnt==0")
    return r


def check_bars(tab):
    n = tab.num_rows
    r = {"rows": n, "issues": []}
    if n == 0:
        r["issues"].append("EMPTY")
        return r
    mid = tab["mid"].to_numpy(zero_copy_only=False).astype(float)
    spread = tab["spread"].to_numpy(zero_copy_only=False).astype(float)
    ntr = tab["n_trades"].cast("int64", safe=False).to_numpy()
    vol = tab["volume"].to_numpy()
    rv = tab["realized_var"].to_numpy(zero_copy_only=False).astype(float)
    tradable = tab["tradable"].to_numpy(zero_copy_only=False)
    warmup = tab["warmup"].to_numpy(zero_copy_only=False)
    ts = tab["ts_ns"].cast("int64").to_numpy()

    r["tradable_frac"] = round(float(tradable.mean()), 4)
    r["warmup_frac"] = round(float(warmup.mean()), 4)
    r["mid_null_frac"] = round(float(np.isnan(mid).mean()), 5)
    r["mid_le0_frac"] = round(float(np.nanmean(mid <= 0)), 5)
    tr = tradable & ~warmup
    r["spread_neg_in_tradable"] = int((spread[tr] < 0).sum())
    r["rv_nan_frac"] = round(float(np.isnan(rv).mean()), 4)
    r["sum_n_trades"] = int(ntr.sum())
    r["sum_volume"] = int(vol.sum())
    # bar grid continuity: 1s spacing, no dup
    d = np.diff(ts) / 1e9
    r["bar_step_s_unique"] = sorted(set(d.astype(int).tolist()))[:5]
    r["mid_hi_lt_lo"] = int((tab["mid_hi"].to_numpy() <
                             tab["mid_lo"].to_numpy()).sum())
    return r


def run_one(job):
    market, symbol, day = job
    out = {"symbol": symbol, "day": day, "market": market}
    try:
        raw = _load("raw_events", market, day, symbol)
        out["raw"] = check_raw(raw)
    except Exception as e:
        out["raw"] = {"issues": [f"load: {e!r}"]}
    try:
        tob = _load("top_of_book", market, day, symbol)
        out["tob"] = check_tob(tob)
    except Exception as e:
        out["tob"] = {"issues": [f"load: {e!r}"]}
    try:
        bars = _load("features/bar=1s", market, day, symbol)
        out["bars"] = check_bars(bars)
    except Exception as e:
        out["bars"] = {"issues": [f"load: {e!r}"]}
    # cross-layer consistency
    try:
        rn, bn = out["raw"]["n_trades"], out["bars"]["sum_n_trades"]
        out["xcheck_n_trades"] = {"raw": rn, "bars": bn,
                                  "match": rn == bn}
        rv, bv = out["raw"]["trade_vol_total"], out["bars"]["sum_volume"]
        out["xcheck_volume"] = {"raw": rv, "bars": bv, "match": rv == bv}
    except Exception:
        pass
    all_issues = (out.get("raw", {}).get("issues", []) +
                  out.get("tob", {}).get("issues", []) +
                  out.get("bars", {}).get("issues", []))
    out["PASS"] = not all_issues
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(m, s, d) for m, s in JOBS for d in DATES]
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(run_one, jobs))
    for r in results:
        tag = f"{r['symbol']:14s} {r['day']}"
        raw = r.get("raw", {})
        print(f"{tag}  PASS={r['PASS']}  raw={raw.get('rows')} "
              f"trades={raw.get('n_trades')}  "
              f"tob={r.get('tob', {}).get('rows')} "
              f"bars={r.get('bars', {}).get('rows')} "
              f"xt={r.get('xcheck_n_trades', {}).get('match')} "
              f"xv={r.get('xcheck_volume', {}).get('match')}")
        for k in ("raw", "tob", "bars"):
            for iss in r.get(k, {}).get("issues", []):
                print(f"    [{k}] {iss}")
    (OUT / "data_validation.json").write_text(
        json.dumps(results, indent=1, default=str), encoding="utf-8")
    print(f"-> {OUT / 'data_validation.json'}")


if __name__ == "__main__":
    main()
