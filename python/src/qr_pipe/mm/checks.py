"""Symbol-day quality gate (quick_check), per-day validation (validate_day)
and the checked-universe manifest.

Data checking happens ONLY here (notebook 00): downstream notebooks load the
saved universe via load_universe and never recompute quality.

Exclusion rules are FIXED (decided before any PnL is seen):
    FAIL if crossed_share + locked_share + neg_spread_share > 0.001
         or one_sided_share > 0.01
         or offgrid_share > 0
         or ts not strictly increasing
         or n_trades < cfg.min_trades
         or features/labels missing
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import data, midpath
from .config import MMConfig
from .midpath import duration_ns

QCOLS = ["ts_ns", "phase", "tradable", "bid_px", "ask_px", "crossed", "spread", "n_trades"]
QUALITY_PATH = "quality.parquet"


def universe_key(cfg: MMConfig, days: list[str]) -> str:
    """Stable key for the checked universe: market + symbols + days + min_trades."""
    payload = {
        "market": cfg.market,
        "symbols": sorted(cfg.symbols),
        "days": sorted(days),
        "min_trades": cfg.min_trades,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()[:12]


def save_universe(
    cfg: MMConfig,
    days: list[str],
    quality: pl.DataFrame,
    symbol_days: pl.DataFrame,
) -> Path:
    """Persist the checked universe (symbol_days) + a JSON sidecar manifest.

    Written to ``cfg.cache / "universe" / f"{key}.parquet"`` where ``key`` is
    ``universe_key(cfg, days)``. Returns the parquet path.
    """
    key = universe_key(cfg, days)
    out = cfg.cache / "universe" / f"{key}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    symbol_days.write_parquet(out)
    manifest = {
        "symbols": sorted(symbol_days["symbol"].unique().to_list()),
        "days": sorted(days),
        "start": min(days) if days else None,
        "end": max(days) if days else None,
        "market": cfg.market,
        "min_trades": cfg.min_trades,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_pass": int(symbol_days.height),
        "n_fail": int(quality.filter(~pl.col("pass")).height),
    }
    out.with_suffix(".json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


def load_universe(cfg: MMConfig) -> pl.DataFrame:
    """Read the symbol_days manifest saved by 00_data_check. Never computes."""
    days = data.trading_days(cfg)
    key = universe_key(cfg, days)
    p = cfg.cache / "universe" / f"{key}.parquet"
    if not p.exists():
        span = f"{days[0]}..{days[-1]}" if days else "<empty>"
        raise FileNotFoundError(
            f"Проверенная вселенная не найдена / checked universe not found: {p}\n"
            f"Запустите 00_data_check с теми же параметрами / "
            f"run 00_data_check with the same QR_MM_SYMBOLS / QR_START / QR_END "
            f"(symbols={','.join(cfg.symbols)}, days={span}, n={len(days)})"
        )
    return pl.read_parquet(p)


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
    nt = m.get("n_trades")
    if nt is not None and nt < cfg.min_trades:
        reasons.append(f"n_trades={nt}")
    return (len(reasons) == 0, "; ".join(reasons))


def quick_check(cfg: MMConfig, days: list[str], force: bool = False) -> pl.DataFrame:
    """Quality table keyed by (date, symbol); cached at cache/quality.parquet.

    Only (date, symbol) pairs missing from the cache are recomputed. With
    ``force=True`` the cached rows for the requested (date, symbol) pairs are
    dropped first, so they are recomputed against the current spec (use after
    a features rebuild, e.g. when an instrument tick changed).
    """
    cache_p = cfg.cache / QUALITY_PATH
    cached = pl.read_parquet(cache_p) if cache_p.exists() else pl.DataFrame(
        schema={"date": pl.String, "symbol": pl.String})
    if force and cached.height:
        # Drop cached rows for the requested (date, symbol) pairs so they are
        # recomputed against the current spec (post-rebuild).
        drop = pl.DataFrame(
            {"date": [d for d in days for _ in cfg.symbols],
             "symbol": [s for _ in days for s in cfg.symbols]},
        )
        cached = cached.join(drop, on=["date", "symbol"], how="anti")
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

    # Restrict to the requested symbols: quality.parquet is an append-only cache
    # across all runs, so filtering only by date would leak symbols (e.g. USDRUBF)
    # that were checked in earlier runs but are not in the current request.
    sel = combined.filter(pl.col("date").is_in(days) & pl.col("symbol").is_in(cfg.symbols))
    verdicts = [
        _verdict(r, cfg) for r in sel.iter_rows(named=True)
    ]
    sel = sel.with_columns(
        pl.Series("pass", [v[0] for v in verdicts]),
        pl.Series("reason", [v[1] for v in verdicts]),
        # dead-hole warning (e.g. morning gap inside a "tradable" segment);
        # informational only, does not affect `pass`
        (pl.col("max_gap_s") > 600).fill_null(False).alias("gap_warn"),
    )
    return sel


BOOK_COLS = ["ts_ns", "tradable", "phase", "bid_px", "ask_px", "crossed"]


def quick_book_check(cfg: MMConfig, days: list[str]) -> pl.DataFrame:
    """Lightweight book-validity check keyed by (date, symbol).

    Reads ONLY ``top_of_book`` (no features/labels): per symbol-day counts the
    share of tradable packets with a crossed / locked / negative / one-sided
    book and whether timestamps are strictly increasing. ``n_trades`` comes
    from the raw ``day_index``. Used by the rub_flow "book-only" mode (00) so
    the universe can be checked on the raw range without building features.
    """
    import pyarrow.compute as pc
    import pyarrow.dataset as ds
    from . import sample

    rows = []
    for day in days:
        p = Path(cfg.store) / "top_of_book" / f"market={cfg.market}" / f"date={day}" / "part-0.parquet"
        if not p.exists():
            for s in cfg.symbols:
                rows.append({"date": day, "symbol": s, "missing": "tob"})
            continue
        t = ds.dataset(str(p), format="parquet").to_table(
            columns=["symbol", "ts_ns", "tradable", "phase", "bid_px", "ask_px", "crossed"],
            filter=pc.field("symbol").isin(cfg.symbols),
        )
        df = pl.from_arrow(t).sort("symbol", "ts_ns")
        idx = sample.day_index(cfg, day, names=cfg.symbols)
        ntr = dict(zip(idx["symbol"], idx["n_trades"])) if idx.height else {}
        for s in cfg.symbols:
            g = df.filter(pl.col("symbol") == s)
            if g.height == 0:
                rows.append({"date": day, "symbol": s, "missing": "no packets"})
                continue
            n = g.height
            ts = g["ts_ns"].cast(pl.Int64).to_numpy()
            trad = g["tradable"].to_numpy()
            bid = g["bid_px"].cast(pl.Float64).to_numpy()
            ask = g["ask_px"].cast(pl.Float64).to_numpy()
            crossed = g["crossed"].fill_null(False).to_numpy()
            t_idx = np.flatnonzero(trad)
            if t_idx.size == 0:
                rows.append({"date": day, "symbol": s, "n_packets": n,
                             "n_tradable": 0, "n_trades": ntr.get(s, 0),
                             "ts_strictly_increasing": bool((np.diff(ts) > 0).all()),
                             "crossed_share": np.nan, "locked_share": np.nan,
                             "neg_spread_share": np.nan, "one_sided_share": np.nan,
                             "max_gap_s": 0.0})
                continue
            sp = ask[t_idx] - bid[t_idx]
            one_sided = np.isnan(bid[t_idx]) | np.isnan(ask[t_idx])
            crossed_share = float(np.nanmean(crossed[t_idx].astype("float64")))
            locked_share = float(np.nanmean(sp == 0))
            neg_share = float(np.nanmean(sp < 0))
            rows.append({"date": day, "symbol": s, "n_packets": n,
                         "n_tradable": int(t_idx.size), "n_trades": ntr.get(s, 0),
                         "ts_strictly_increasing": bool((np.diff(ts) > 0).all()),
                         "crossed_share": crossed_share, "locked_share": locked_share,
                         "neg_spread_share": neg_share,
                         "one_sided_share": float(one_sided.mean()),
                         "max_gap_s": 0.0})
    if not rows:
        return pl.DataFrame(schema={"date": pl.String, "symbol": pl.String})
    q = pl.DataFrame(rows)
    verdicts = [_verdict(r, cfg) for r in q.iter_rows(named=True)]
    return q.with_columns(
        pl.Series("pass", [v[0] for v in verdicts]),
        pl.Series("reason", [v[1] for v in verdicts]),
    )


VAL_PACKET_COLS = ["ts_ns", "tradable", "phase", "bid_px", "ask_px", "mid"]


def validate_day(cfg: MMConfig, day: str, symbol: str) -> dict:
    """Features/labels sanity metrics for one symbol-day (real data only)."""
    out: dict = {"date": day, "symbol": symbol}
    packets = data.load_packets(cfg, day, symbol, VAL_PACKET_COLS)
    labels = data.load_labels(cfg, day, symbol)

    # 1. features/labels alignment
    out["n_features"] = packets.height
    out["n_labels"] = labels.height
    out["rows_aligned"] = packets.height == labels.height
    ts_f = packets["ts_ns"].cast(pl.Int64).to_numpy()
    ts_l = labels["ts_ns"].cast(pl.Int64).to_numpy()
    out["ts_equal_share"] = float((ts_f == ts_l).mean()) if len(ts_f) == len(ts_l) and len(ts_f) else np.nan

    # 2. MidPath dm(1s) vs qr label y_mid_asof_ticks_1000ms
    mp = midpath.midpath_from_packets(packets)
    tick_px = cfg.tick(symbol)
    dm = (mp.at(ts_f, duration_ns("1s")) - mp.mid) / tick_px
    y = labels["y_mid_asof_ticks_1000ms"].to_numpy() if "y_mid_asof_ticks_1000ms" in labels.columns else np.full(len(ts_l), np.nan)
    n = min(len(dm), len(y))
    dm, y = dm[:n], y[:n]
    both = np.isfinite(dm) & np.isfinite(y)
    out["dm1s_match_share"] = float((np.abs(dm[both] - y[both]) < 1e-9).mean()) if both.any() else np.nan
    out["dm1s_null_pattern_share"] = float((np.isfinite(dm) == np.isfinite(y)).mean()) if n else np.nan
    out["dm1s_max_abs_diff"] = float(np.abs(dm[both] - y[both]).max()) if both.any() else np.nan
    return out
