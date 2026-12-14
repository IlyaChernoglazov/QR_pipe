"""Reusable per-column validation for store partitions.

Adapted from scripts/validate_cny_data.py so notebooks can deep-check
arbitrary (market, symbol, day) triples instead of duplicating the logic.
Every function returns a dict of stats plus an "issues" list; an empty
issues list means PASS.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.dataset as ds

STORE = Path(r"C:\QR_pipe\store")
PRICE_SCALE = 1e8


def partition(layer: str, market: str, day: str, store: Path | str = STORE) -> Path:
    return (
        Path(store) / layer / f"market={market}" / f"date={day}" / "part-0.parquet"
    )


def load_symbol(
    layer: str, market: str, day: str, symbol: str, store: Path | str = STORE
):
    fp = partition(layer, market, day, store)
    if not fp.exists():
        raise FileNotFoundError(str(fp))
    return ds.dataset(str(fp), format="parquet").to_table(
        filter=pc.field("symbol") == symbol
    )


def check_raw(tab, px_bounds: tuple[float, float] | None = None):
    """raw_events per-symbol checks (L3 event stream)."""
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

    r["seq_strictly_incr"] = bool((np.diff(seq.astype(np.int64)) > 0).all())
    r["ts_nondecr"] = bool((np.diff(ts) >= 0).all())
    if not r["seq_strictly_incr"]:
        r["issues"].append("seq not increasing")
    if not r["ts_nondecr"]:
        r["issues"].append("ts not non-decreasing")
    acts, actc = np.unique(act, return_counts=True)
    r["actions"] = {int(a): int(c) for a, c in zip(acts, actc)}
    if (~np.isin(act, [0, 1, 2])).any():
        r["issues"].append(f"unknown action values: {acts}")
    sides, sidec = np.unique(side, return_counts=True)
    r["sides"] = {s: int(c) for s, c in zip(sides, sidec)}
    r["systems"] = sorted(set(tab["system"].to_pylist()) - {None})

    add, cxl, trd = act == 1, act == 0, act == 2
    # price==0 is a valid market order (kept out of the resting levels in
    # qr-lob). Negative add prices are legitimate when the instrument is
    # quoted as a signed basis (swap, px_bounds lower bound < 0); otherwise
    # they are a real problem.
    allow_neg = bool(px_bounds and px_bounds[0] < 0)
    # For a signed-basis instrument (swap, px_bounds[0] < 0) both add and
    # trade prices may legitimately be <= 0 (negative basis, market fill at
    # zero). For spot/futures they are real problems.
    r["add_px_lt0"] = int((price[add] < 0).sum())
    r["add_px_eq0"] = int((price[add] == 0).sum())
    r["add_vol_le0"] = int((vol[add] <= 0).sum())
    r["cxl_vol_le0"] = int((vol[cxl] <= 0).sum())
    r["trade_px_le0"] = int((tp[trd] <= 0).sum())
    r["trade_vol_le0"] = int((vol[trd] <= 0).sum())
    r["trade_tid_neg"] = int((tid[trd] < 0).sum())
    bad_px = (not allow_neg) and (r["add_px_lt0"] or r["trade_px_le0"])
    if bad_px or r["add_vol_le0"] or r["trade_vol_le0"]:
        r["issues"].append("nonpositive px/vol")
    r["n_orders"] = int(len(np.unique(oid[add | cxl])))
    r["n_trades"] = int(trd.sum())
    r["trade_vol_total"] = int(vol[trd].sum())
    r["flags_vals"] = sorted(set(flags.tolist()))[:10]
    r["first_utc"] = str(np.datetime64(int(ts.min()), "ns"))
    r["last_utc"] = str(np.datetime64(int(ts.max()), "ns"))
    r["span_h"] = round((ts.max() - ts.min()) / 3.6e12, 2)
    px = price[add & (price > 0)] / PRICE_SCALE
    r["px_min"] = float(px.min()) if len(px) else None
    r["px_max"] = float(px.max()) if len(px) else None
    if px_bounds and len(px):
        if px.min() < px_bounds[0] or px.max() > px_bounds[1]:
            r["issues"].append(
                f"px out of bounds {px_bounds}: [{px.min()}, {px.max()}]"
            )
    # order-id hygiene: every cancel/trade row must reference a live add
    seen, live, orphan = set(), set(), 0
    for a, o in zip(act.tolist(), oid.tolist()):
        if a == 1:
            if o in live:
                orphan += 1
            live.add(o)
            seen.add(o)
        else:
            if o not in seen:
                orphan += 1
            live.discard(o)
    r["orphan_order_refs"] = int(orphan)
    if orphan:
        r["issues"].append(f"{orphan} cancels/trades without a prior add")
    return r


def check_tob(tab):
    """top_of_book per-symbol checks."""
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
    both = (bp > 0) & (ap > 0)
    r["frac_both_sides"] = round(float(both.mean()), 4)
    r["frac_crossed_flag"] = round(float(crossed.mean()), 4)
    actual_cross = (bp >= ap) & both
    r["frac_crossed_actual"] = round(float(actual_cross.mean()), 4)
    r["crossed_flag_mismatch"] = int((actual_cross != crossed).sum())
    r["tradable_frac"] = round(float(tradable.mean()), 4)
    ph, phc = np.unique(phase, return_counts=True)
    r["phases"] = {s: int(c) for s, c in zip(ph, phc)}
    r["qty_neg"] = int(((bq < 0) | (aq < 0)).sum())
    r["qty_pos_cnt0"] = int(
        ((bq > 0) & (bc <= 0) | (aq > 0) & (ac <= 0)).sum()
    )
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
    """features/bar=1s per-symbol checks."""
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
    d = np.diff(ts) / 1e9
    r["bar_step_s_unique"] = sorted(set(d.astype(int).tolist()))[:5]
    r["mid_hi_lt_lo"] = int(
        (tab["mid_hi"].to_numpy() < tab["mid_lo"].to_numpy()).sum()
    )
    if r["mid_hi_lt_lo"]:
        r["issues"].append("mid_hi < mid_lo")
    return r


def check_symbol_day(
    market: str,
    symbol: str,
    day: str,
    *,
    store: Path | str = STORE,
    px_bounds: tuple[float, float] | None = None,
    layers: tuple[str, ...] = ("raw_events", "top_of_book", "features/bar=1s"),
):
    """All layer checks for one (market, symbol, day); PASS if no issues."""
    out = {"symbol": symbol, "day": day, "market": market}
    for layer, fn, key in (
        ("raw_events", lambda t: check_raw(t, px_bounds), "raw"),
        ("top_of_book", check_tob, "tob"),
        ("features/bar=1s", check_bars, "bars"),
    ):
        if layer not in layers:
            continue
        try:
            out[key] = fn(load_symbol(layer, market, day, symbol, store))
        except Exception as e:
            out[key] = {"issues": [f"load: {e!r}"]}
    try:
        rn, bn = out["raw"]["n_trades"], out["bars"]["sum_n_trades"]
        out["xcheck_n_trades"] = {"raw": rn, "bars": bn, "match": rn == bn}
        rv, bv = out["raw"]["trade_vol_total"], out["bars"]["sum_volume"]
        out["xcheck_volume"] = {"raw": rv, "bars": bv, "match": rv == bv}
        if rn != bn or rv != bv:
            out.setdefault("xcheck_issues", []).append("raw vs bars mismatch")
    except Exception:
        pass
    out["PASS"] = not any(
        out.get(k, {}).get("issues") for k in ("raw", "tob", "bars")
    ) and not out.get("xcheck_issues")
    return out
