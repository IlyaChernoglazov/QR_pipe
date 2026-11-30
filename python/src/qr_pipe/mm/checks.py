"""Symbol-day quality gate (quick_check) and per-day validation (validate_day).

Exclusion rules are FIXED (decided before any PnL is seen):
    FAIL if crossed_share + locked_share + neg_spread_share > 0.001
         or one_sided_share > 0.01
         or offgrid_share > 0
         or ts not strictly increasing
         or n_trades < cfg.min_trades
         or features/labels missing
"""
from __future__ import annotations

import numpy as np
import polars as pl

from . import data, decisions
from .config import MMConfig
from .markout import duration_ns
from .tape import FillTable, _fills, _replay

QCOLS = ["ts_ns", "phase", "tradable", "bid_px", "ask_px", "crossed", "spread", "n_trades"]
QUALITY_PATH = "quality.parquet"


def _metrics(packets: pl.DataFrame, tick_scaled: int, crossed_batches: int | None = None) -> dict:
    """All quick_check metrics for one symbol-day packet frame (pure, testable)."""
    n = packets.height
    ts = packets["ts_ns"].cast(pl.Int64).to_numpy()
    trad = packets["tradable"].to_numpy()
    phase = packets["phase"].to_numpy()
    crossed = packets["crossed"].fill_null(False).to_numpy()
    spread = packets["spread"].to_numpy().astype("float64")
    bid = packets["bid_px"].to_numpy().astype("float64")
    ask = packets["ask_px"].to_numpy().astype("float64")
    ntr = packets["n_trades"].fill_null(0).to_numpy().astype("float64")

    m: dict = {"n_packets": n}
    m["ts_strictly_increasing"] = bool((np.diff(ts) > 0).all()) if n > 1 else True

    t_idx = np.flatnonzero(trad)
    if t_idx.size == 0:
        m.update(n_tradable=0, crossed_share=np.nan, locked_share=np.nan,
                 neg_spread_share=np.nan, one_sided_share=np.nan,
                 spread_p50=np.nan, spread_p90=np.nan, spread_p99=np.nan,
                 offgrid_share=np.nan, max_gap_s=np.nan, n_trades=0)
    else:
        sp = spread[t_idx]
        m["n_tradable"] = int(t_idx.size)
        m["crossed_share"] = float(np.nanmean(crossed[t_idx].astype("float64")))
        m["locked_share"] = float(np.nanmean(sp == 0))
        m["neg_spread_share"] = float(np.nanmean(sp < 0))
        one_sided = np.isnan(bid[t_idx]) | np.isnan(ask[t_idx])
        m["one_sided_share"] = float(one_sided.mean())
        sp_ticks = sp / tick_scaled  # spread is x1e8-scaled like prices
        if np.isfinite(sp_ticks).any():
            m["spread_p50"], m["spread_p90"], m["spread_p99"] = (
                float(np.nanpercentile(sp_ticks, q)) for q in (50, 90, 99)
            )
        else:
            m["spread_p50"] = m["spread_p90"] = m["spread_p99"] = np.nan
        off_b = np.isfinite(bid[t_idx]) & (bid[t_idx] % tick_scaled != 0)
        off_a = np.isfinite(ask[t_idx]) & (ask[t_idx] % tick_scaled != 0)
        m["offgrid_share"] = float((off_b | off_a).mean())
        m["n_trades"] = int(ntr[t_idx].sum())
        # max gap inside tradable segments (runs of equal (tradable, phase))
        new = np.ones(n, bool)
        new[1:] = (trad[1:] != trad[:-1]) | (phase[1:] != phase[:-1])
        seg = np.cumsum(new) - 1
        dt = np.diff(ts)
        inside = (seg[1:] == seg[:-1]) & trad[1:]
        m["max_gap_s"] = float(dt[inside].max() / 1e9) if inside.any() else 0.0
    m["crossed_continuous_batches"] = crossed_batches
    return m


def _verdict(m: dict, cfg: MMConfig) -> tuple[bool, str]:
    reasons = []
    if m.get("missing"):
        reasons.append(str(m["missing"]))

    def f(key):
        v = m.get(key)
        return float(v) if v is not None and np.isfinite(v) else None

    bad = [f(k) for k in ("crossed_share", "locked_share", "neg_spread_share")]
    if any(v is None for v in bad):
        reasons.append("no_tradable_packets")
    elif sum(bad) > 0.001:
        reasons.append(f"bad_book_share={sum(bad):.4f}")
    os_ = f("one_sided_share")
    if os_ is not None and os_ > 0.01:
        reasons.append(f"one_sided={os_:.4f}")
    off = f("offgrid_share")
    if off is not None and off > 0:
        reasons.append(f"offgrid={off:.6f}")
    if not m.get("ts_strictly_increasing", True):
        reasons.append("ts_not_increasing")
    if (m.get("n_trades") or 0) < cfg.min_trades:
        reasons.append(f"n_trades={m.get('n_trades')}")
    return (len(reasons) == 0, "; ".join(reasons))


def quick_check(cfg: MMConfig, days: list[str]) -> pl.DataFrame:
    """Quality table keyed by (date, symbol); cached at cache/quality.parquet.

    Only (date, symbol) pairs missing from the cache are recomputed.
    """
    cache_p = cfg.cache / QUALITY_PATH
    cached = pl.read_parquet(cache_p) if cache_p.exists() else pl.DataFrame(
        schema={"date": pl.String, "symbol": pl.String})
    have = set(map(tuple, cached.select(["date", "symbol"]).rows())) if cached.height else set()

    rows = []
    for day in days:
        report = data.load_report(cfg, day)
        lob = report.get("lob", {}) if report else {}
        for symbol in data.raw_symbols(cfg, day):
            if (day, symbol) in have:
                continue
            fp_exists = (cfg.store / "features" / "bar=event" / f"market={cfg.market}"
                         / f"date={day}" / "part-0.parquet").exists()
            lp_exists = (cfg.store / "labels" / "bar=event" / f"market={cfg.market}"
                         / f"date={day}" / "part-0.parquet").exists()
            if not (fp_exists and lp_exists):
                rows.append({"date": day, "symbol": symbol,
                             "missing": "features" if not fp_exists else "labels",
                             "n_packets": None})
                continue
            try:
                packets = data.load_packets(cfg, day, symbol, QCOLS)
            except Exception as exc:
                rows.append({"date": day, "symbol": symbol, "missing": f"load:{exc}",
                             "n_packets": None})
                continue
            cb = lob.get(symbol, {}).get("crossed_continuous_batches")
            m = _metrics(packets, cfg.tick_scaled(symbol), cb)
            m.update(date=day, symbol=symbol)
            rows.append(m)

    if rows:
        new = pl.DataFrame(rows)
        combined = pl.concat([cached, new], how="diagonal_relaxed") if cached.height else new
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        combined.write_parquet(cache_p)
    else:
        combined = cached

    sel = combined.filter(pl.col("date").is_in(days))
    verdicts = [
        _verdict(r, cfg) for r in sel.iter_rows(named=True)
    ]
    sel = sel.with_columns(
        pl.Series("pass", [v[0] for v in verdicts]),
        pl.Series("reason", [v[1] for v in verdicts]),
    )
    return sel


def validate_day(cfg: MMConfig, day: str, symbol: str) -> dict:
    """End-to-end sanity metrics for one symbol-day (real data only)."""
    out: dict = {"date": day, "symbol": symbol}
    needed = sorted(set(decisions.CORE_COLUMNS) | {"n_trades"})
    packets = data.load_packets(cfg, day, symbol, needed)
    labels = data.load_labels(cfg, day, symbol)

    # 1. features/labels alignment
    out["n_features"] = packets.height
    out["n_labels"] = labels.height
    out["rows_aligned"] = packets.height == labels.height
    ts_f = packets["ts_ns"].cast(pl.Int64).to_numpy()
    ts_l = labels["ts_ns"].cast(pl.Int64).to_numpy()
    out["ts_equal_share"] = float((ts_f == ts_l).mean()) if len(ts_f) == len(ts_l) and len(ts_f) else np.nan

    # 2. MidPath dm(1s) vs qr label y_mid_asof_ticks_1000ms
    midpath = decisions.midpath_from_packets(packets)
    tick_px = cfg.tick(symbol)
    dm = (midpath.at(ts_f, duration_ns("1s")) - midpath.mid) / tick_px
    y = labels["y_mid_asof_ticks_1000ms"].to_numpy() if "y_mid_asof_ticks_1000ms" in labels.columns else np.full(len(ts_l), np.nan)
    n = min(len(dm), len(y))
    dm, y = dm[:n], y[:n]
    both = np.isfinite(dm) & np.isfinite(y)
    out["dm1s_match_share"] = float((np.abs(dm[both] - y[both]) < 1e-9).mean()) if both.any() else np.nan
    out["dm1s_null_pattern_share"] = float((np.isfinite(dm) == np.isfinite(y)).mean()) if n else np.nan
    out["dm1s_max_abs_diff"] = float(np.abs(dm[both] - y[both]).max()) if both.any() else np.nan

    # 3-5. L3 replay + fill invariants + passive legs
    tape = data.load_raw_tape(cfg, day, symbol)
    trad = packets["tradable"].to_numpy()
    phase = packets["phase"].to_numpy()
    valid = decisions._valid_book(packets)
    seg_id = decisions._seg_ids(trad, phase)
    dec_ts, idx = decisions.decision_grid(
        ts_f, trad, seg_id, midpath.seg_end, valid,
        cfg.decision_ms * 1_000_000, int(cfg.warmup_s * 1e9),
    )
    ref_bid = packets["bid_px"].fill_null(0).to_numpy()[idx]
    ref_ask = packets["ask_px"].fill_null(0).to_numpy()[idx]
    # single replay: ahead + passive-leg bookkeeping, then fills (same as build_fill_table)
    tick_scaled = cfg.tick_scaled(symbol)
    offsets = np.asarray(list(cfg.offsets), np.int64)
    join_idx = np.searchsorted(tape.ts, dec_ts + cfg.latency_ms * 1_000_000, side="right").astype(np.int64)
    ahead, pf_idx, pf_ts, pf_side, pf_price, pf_add, unknown = _replay(
        tape.ts, tape.action, tape.side.astype(np.int64), tape.order_id, tape.price,
        tape.volume, tape.trade_id, tape.trade_price, join_idx, ref_bid, ref_ask,
        np.int64(tick_scaled), offsets,
    )
    end_ts = dec_ts + cfg.latency_ms * 1_000_000 + cfg.lifetime_ms * 1_000_000
    fill_tt, fill_l3 = _fills(join_idx, end_ts, ref_bid, ref_ask, np.int64(tick_scaled),
                            offsets, ahead, pf_idx, pf_ts, pf_side, pf_price, pf_add)
    ft = FillTable(dec_ts, join_idx, offsets, ahead, fill_tt, fill_l3,
                   int(len(pf_idx)), int(unknown))
    out["n_decisions"] = len(dec_ts)

    # ahead at offset 0 == packet bid_qty/ask_qty as-of join time
    join_ts = dec_ts + cfg.latency_ms * 1_000_000
    j_idx = np.searchsorted(ts_f, join_ts, "right") - 1
    j_ok = j_idx >= 0
    bq = packets["bid_qty"].fill_null(0).to_numpy()
    aq = packets["ask_qty"].fill_null(0).to_numpy()
    k0 = int(ft.offsets[0])
    j0 = np.clip(j_idx, 0, len(ts_f) - 1)
    out["ahead0_bid_match"] = float((ft.ahead[j_ok, 0, 0 - k0] == bq[j0[j_ok]]).mean()) if j_ok.any() else np.nan
    out["ahead0_ask_match"] = float((ft.ahead[j_ok, 1, 0 - k0] == aq[j0[j_ok]]).mean()) if j_ok.any() else np.nan

    # invariant fill_l3 <= fill_tt (both set)
    both_set = (ft.fill_l3 >= 0) & (ft.fill_tt >= 0)
    viol = (ft.fill_l3 > ft.fill_tt) & both_set
    out["fill_l3_gt_tt_violations"] = int(viol.sum())
    # l3 fill without tt fill is legal (same-price-after-join); tt without l3 is not
    out["fill_tt_without_l3"] = int(((ft.fill_tt >= 0) & (ft.fill_l3 < 0)).sum())

    # passive fills vs unique trades in the raw tape
    tr_mask = tape.action == 2
    uniq_trades = np.unique(tape.trade_id[tr_mask & (tape.trade_id >= 0)]).size
    out["passive_fills"] = ft.passive_fills
    out["unique_trades_raw"] = int(uniq_trades)
    out["passive_per_trade"] = ft.passive_fills / uniq_trades if uniq_trades else np.nan
    out["unknown_legs"] = ft.unknown_legs

    # share of passive legs whose order price == trade_price, restricted to
    # passive fills in tradable phases (pf price vs the leg's trade_price)
    trad_ts = ts_f[trad]
    in_trad = np.isin(pf_ts, trad_ts)
    tp = tape.trade_price[pf_idx]
    match = pf_price == tp
    out["passive_price_match_share_tradable"] = float(match[in_trad].mean()) if in_trad.any() else np.nan
    out["passive_price_match_share_all"] = float(match.mean()) if len(match) else np.nan
    return out
