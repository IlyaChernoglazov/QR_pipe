"""Stage S2: market-making baseline + fill-markout measurement layer.

Heavy compute lives in Rust (qr-sim engine markouts, `qr synth` stand);
this module only builds sim configs and aggregates the parquet outputs
with polars.

Conventions: prices in raw_events/parquet are fixed-point Int64 x1e8;
the mid_* markout columns are already float price units. `tick` args are
fixed-point (100_000 == 0.001). Currency results multiply qty by `lot`.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import polars as pl

from .config import MMConfig, REPO

SCALE = 100_000_000.0
MSK = "Europe/Moscow"
SECOND = 1_000_000_000

DEFAULT_HORIZONS_MS = (0, 100, 1000, 5000, 30000, 60000, 300000)


def _qr() -> str:
    return str(MMConfig().qr_bin)


def baseline_config(
    symbol: str = "CNYRUBF",
    start: str = "",
    end: str = "",
    *,
    size: int = 10,
    max_inventory: int = 50,
    skew_step: int = 20,
    latency_us: float = 1000.0,
    queue_position: float = 1.0,
    horizons_ms=DEFAULT_HORIZONS_MS,
    windows=None,
    improve_min_spread_ticks: int = 0,
    sigma_file=None,
    sigma_backoff=None,
    sigma_pull=None,
    tick: int = 100_000,
    lot: int = 1000,
    fees=None,
    market: str = "futures",
    store=None,
    out=None,
    calendar=None,
) -> dict:
    """Config dict for `qr_pipe.sim.run` / `backtest.run_variants`.

    `latency_us` is the ROUND TRIP: it is split symmetrically into
    md_latency = order_latency = latency_us/2 (decision sees the book
    half a trip stale, order arrives half a trip late) and
    cancel_latency = fill_latency = latency_us/2.
    """
    cfg = MMConfig()
    params = {
        "size": int(size),
        "max_inventory": int(max_inventory),
        "skew_step": int(skew_step),
        "tick_size": int(tick),
        "improve_min_spread_ticks": int(improve_min_spread_ticks),
    }
    if windows is not None:
        params["windows"] = list(windows)
    if sigma_file is not None:
        params["sigma_file"] = str(sigma_file)
    if sigma_backoff is not None:
        params["sigma_backoff"] = float(sigma_backoff)
    if sigma_pull is not None:
        params["sigma_pull"] = float(sigma_pull)
    half = int(round(latency_us * 500))  # us -> ns, half of round trip
    if fees is None:
        fees = {"maker_bps": 0.0, "taker_bps": 0.45 if market == "fx" else 0.44}
    return {
        "store": str(store or cfg.store),
        "out": str(out or cfg.store / "sim"),
        "market": market,
        "start": start or cfg.start or "",
        "end": end or cfg.end or "",
        "symbols": [symbol],
        "strategy": "mm_baseline",
        "params": params,
        "calendar": str(calendar or cfg.calendar),
        "section_map": str(cfg.section_map),
        "lot_sizes": {symbol: int(lot)},
        "fees": {market: dict(fees)},
        "md_latency_ns": half,
        "order_latency_ns": half,
        "cancel_latency_ns": half,
        "fill_latency_ns": half,
        "flatten": "none",
        "bar": "1s",
        "queue_position": float(queue_position),
        "max_position": 4 * int(max_inventory),
        "max_order_qty": 10**6,
        "symbol_max_position": {symbol: 4 * int(max_inventory)},
        "symbol_max_order_qty": {symbol: max(int(size), 100)},
        "markout_horizons_ns": [int(h) * 1_000_000 for h in horizons_ms],
    }


def synth_store(out_dir, **params) -> Path:
    """Generate a synthetic raw_events store via `qr synth`.

    Skips generation when synth_meta.json already holds identical params.
    """
    out = Path(out_dir)
    meta = out / "synth_meta.json"
    if meta.exists():
        try:
            existing = json.loads(meta.read_text(encoding="utf-8")).get("params")
            if existing == params:
                return out
        except (json.JSONDecodeError, KeyError):
            pass
    result = subprocess.run(
        [_qr(), "synth", "--out", str(out), "--params", json.dumps(params)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"qr synth failed ({result.returncode}):\n{result.stderr}")
    return out


def synth_config(store, start: str, end: str, *, symbol: str = "SYN", tick: int = 100_000,
                 lot: int = 1, horizons_ms=DEFAULT_HORIZONS_MS, out=None) -> dict:
    """mm_baseline config for a synthetic stand (market "synth")."""
    return {
        "store": str(store),
        "out": str(out or Path(store) / "sim"),
        "market": "synth",
        "start": start,
        "end": end,
        "symbols": [symbol],
        "strategy": "mm_baseline",
        "params": {
            "size": 1,
            "max_inventory": 10**6,
            "skew_step": 0,
            "tick_size": int(tick),
            "windows": ["10:00:00-13:59:59"],
        },
        "fallback_continuous": {"synth": ["10:00:00-14:00:00"]},
        "lot_sizes": {symbol: int(lot)},
        "queue_position": 0.0,
        "max_position": 10**6,
        "max_order_qty": 10**6,
        "flatten": "none",
        "bar": "1s",
        # no calendar/section_map: market "synth" has no instruments-map
        # section; without a calendar the engine uses fallback_continuous
        "markout_horizons_ns": [int(h) * 1_000_000 for h in horizons_ms],
    }


def _s(col: str = "side") -> pl.Expr:
    return pl.when(pl.col(col) == "B").then(1.0).otherwise(-1.0)


def horizon_columns(df: pl.DataFrame, kind: str = "mid") -> list[str]:
    return sorted(
        (c for c in df.columns if c.startswith(f"{kind}_") and c.endswith("ms")),
        key=lambda c: int(c[len(kind) + 1 : -2]),
    )


def load_markouts(run_dir, tick: int = 100_000, lot: int = 1000) -> pl.DataFrame:
    """markouts.parquet enriched: queue-at-entry from orders.parquet
    (status=='active'), edge/adv/mo per horizon in ticks, MSK day/hour,
    size_bucket and qa_bucket."""
    run_dir = Path(run_dir)
    mk = pl.read_parquet(run_dir / "markouts.parquet")
    orders = (
        pl.read_parquet(run_dir / "orders.parquet")
        .filter(pl.col("status") == "active")
        .unique(subset=["id"], keep="first")
        .select(
            pl.col("id").alias("order_id"),
            pl.col("queue_ahead").alias("q_ahead0"),
            pl.col("level_qty").alias("level0"),
        )
    )
    mk = mk.join(orders, on="order_id", how="left")
    tick_u = tick / SCALE
    mk = mk.with_columns(
        (pl.col("ts_ns").cast(pl.Datetime("ns", "UTC")).dt.convert_time_zone(MSK)).alias("ts_msk"),
        _s().alias("s"),
        (pl.col("price") / SCALE).alias("price_u"),
        (pl.col("q_ahead0") / pl.when(pl.col("level0") > 0).then(pl.col("level0")).otherwise(None)).alias("q_frac0"),
        (pl.col("qty") * lot).alias("qty_units"),
    )
    mk = mk.with_columns(
        pl.col("ts_msk").dt.date().alias("day"),
        pl.col("ts_msk").dt.hour().alias("hour"),
        (_s() * (pl.col("mid_pre") - pl.col("price_u")) / tick_u).alias("edge_t"),
        pl.when(pl.col("qty") <= 5)
        .then(pl.lit("1-5"))
        .when(pl.col("qty") <= 20)
        .then(pl.lit("6-20"))
        .when(pl.col("qty") <= 100)
        .then(pl.lit("21-100"))
        .otherwise(pl.lit(">100"))
        .alias("size_bucket"),
        pl.when(pl.col("q_frac0").is_null())
        .then(None)
        .when(pl.col("q_frac0") == 0)
        .then(pl.lit("0"))
        .when(pl.col("q_frac0") <= 0.5)
        .then(pl.lit("1-50%"))
        .when(pl.col("q_frac0") <= 0.9)
        .then(pl.lit("50-90%"))
        .otherwise(pl.lit(">90%"))
        .alias("qa_bucket"),
    )
    for col in horizon_columns(mk, "mid"):
        h = col[len("mid") :]  # '_Xms'
        mk = mk.with_columns(
            (_s() * (pl.col(col) - pl.col("mid_pre")) / tick_u).alias(f"adv{h}"),
        )
    mo_exprs = [
        (pl.col("edge_t") + pl.col(f"adv{col[len('mid'):]}")).alias(f"mo{col[len('mid'):]}")
        for col in horizon_columns(mk, "mid")
    ]
    return mk.with_columns(mo_exprs)


def markout_table(mk: pl.DataFrame, by=(), kind: str = "adv") -> pl.DataFrame:
    """Long table group x horizon_ms: n, mean, day-clustered se,
    qty-weighted mean. Cluster se = sqrt(sum_d (sum_i x_i - n_d*mean)^2)/n."""
    cols = horizon_columns(mk, kind)
    keys = list(by)
    day_col = pl.col("day") if "day" in mk.columns else pl.lit("all").alias("day")
    mk = mk.with_columns(day_col.alias("_day"))
    # polars requires >=1 key in group_by; use a sentinel group when `by` is empty
    gkeys = keys if keys else ["_all"]
    if not keys:
        mk = mk.with_columns(pl.lit("all").alias("_all"))
    frames = []
    for col in cols:
        h_ms = int(col[len(kind) + 1 : -2])
        g = mk.filter(pl.col(col).is_finite())
        stats = g.group_by(gkeys + ["_day"]).agg(
            pl.col(col).sum().alias("day_sum"),
            pl.col(col).len().alias("day_n"),
            (pl.col(col) * pl.col("qty")).sum().alias("day_xq"),
            pl.col("qty").sum().alias("day_q"),
        )
        n = stats["day_n"].sum()
        if n == 0:
            continue
        mean = stats["day_sum"].sum() / n
        agg = stats.group_by(gkeys).agg(
            pl.len().alias("n_days"),
            pl.col("day_n").sum().alias("n"),
            pl.col("day_sum").sum().alias("x_sum"),
            ((pl.col("day_sum") - pl.col("day_n") * mean) ** 2).sum().alias("ss"),
            pl.col("day_xq").sum().alias("xq"),
            pl.col("day_q").sum().alias("q"),
        )
        agg = agg.with_columns(
            (pl.col("ss").sqrt() / pl.col("n")).alias("se"),
            (pl.col("x_sum") / pl.col("n")).alias("mean"),
            (pl.col("xq") / pl.when(pl.col("q") > 0).then(pl.col("q")).otherwise(None)).alias("mean_qw"),
            pl.lit(h_ms).alias("horizon_ms"),
        )
        frames.append(agg.select(keys + ["horizon_ms", "n", "n_days", "mean", "se", "mean_qw"]))
    if not frames:
        return pl.DataFrame()
    return pl.concat(frames).sort(keys + ["horizon_ms"])


def pnl_decomposition(run_dir, h_ms: int, tick: int = 100_000, lot: int = 1000) -> pl.DataFrame:
    """Per day and TOTAL: spread/adverse/inventory/fees -> gross/net.

    spread    = sum s*(mid_pre - price)*qty*lot     (edge captured, currency)
    adverse_h = sum s*(mid_h - mid_pre)*qty*lot     (finite mid_h only)
    gross     = day-over-day change of last pnl_gross (positions.parquet)
    inventory = gross - spread - adverse            (residual, exact by construction)
    net       = gross - fees
    """
    run_dir = Path(run_dir)
    mid_col = f"mid_{h_ms}ms"
    mk = load_markouts(run_dir, tick, lot)
    tick_u = tick / SCALE
    daily = (
        mk.with_columns(
            (pl.col("s") * (pl.col("mid_pre") - pl.col("price_u")) * pl.col("qty_units")).alias("_spread"),
            pl.when(pl.col(mid_col).is_finite())
            .then(pl.col("s") * (pl.col(mid_col) - pl.col("mid_pre")) * pl.col("qty_units"))
            .otherwise(0.0)
            .alias("_adv"),
        )
        .group_by("day")
        .agg(
            pl.len().alias("n_fills"),
            pl.col("_spread").sum().alias("spread"),
            pl.col("_adv").sum().alias(f"adverse_{h_ms}ms"),
            (1 - pl.col(mid_col).is_finite().fill_null(False).mean()).alias("censored_share"),
        )
    )
    fills = pl.read_parquet(run_dir / "fills.parquet").with_columns(
        pl.col("ts_ns").cast(pl.Datetime("ns", "UTC")).dt.convert_time_zone(MSK).dt.date().alias("day")
    )
    fees = fills.group_by("day").agg(pl.col("fee").sum().alias("fees"))
    pos = pl.read_parquet(run_dir / "positions.parquet").sort("ts_ns")
    last_per_day = (
        pos.with_columns(
            pl.col("ts_ns").cast(pl.Datetime("ns", "UTC")).dt.convert_time_zone(MSK).dt.date().alias("day")
        )
        .group_by("day")
        .agg(pl.col("pnl_gross").last().alias("pnl_last"))
        .sort("day")
        .with_columns(
            (pl.col("pnl_last") - pl.col("pnl_last").shift(1).fill_null(0.0)).alias("gross")
        )
    )
    out = (
        daily.join(fees, on="day", how="left")
        .join(last_per_day.drop("pnl_last"), on="day", how="left")
        .with_columns(
            pl.col("fees").fill_null(0.0),
            pl.col("gross").fill_null(0.0),
        )
        .with_columns(
            (pl.col("gross") - pl.col("spread") - pl.col(f"adverse_{h_ms}ms")).alias("inventory"),
            (pl.col("gross") - pl.col("fees")).alias("net"),
        )
        .sort("day")
        .with_columns(pl.col("day").cast(pl.Utf8))
    )
    total = out.select(
        pl.lit("TOTAL").cast(pl.Utf8).alias("day"),
        pl.sum("n_fills"),
        pl.sum("spread"),
        pl.sum(f"adverse_{h_ms}ms"),
        pl.mean("censored_share"),
        pl.sum("fees"),
        pl.sum("gross"),
        pl.sum("inventory"),
        pl.sum("net"),
    )
    return pl.concat([out, total])


def plateau_h(table: pl.DataFrame) -> int | None:
    """Smallest horizon (ms) whose adv mean has converged to the last
    horizon's: |adv(h) - adv(h_max)| <= max(2*se(h_max), 0.1*|adv(h_max)|)."""
    if table.is_empty():
        return None
    t = table.sort("horizon_ms")
    last = t.row(-1, named=True)
    tol = max(2 * last["se"], 0.1 * abs(last["mean"]))
    for row in t.iter_rows(named=True):
        if abs(row["mean"] - last["mean"]) <= tol:
            return int(row["horizon_ms"])
    return int(last["horizon_ms"])


def sigma_signal(frozen_dir, inst: str, symbol: str, out, col: str = "sigma2_trade",
                 lookback_days: int = 10) -> Path:
    """Causal score parquet for the mm_baseline sigma layer.

    score = percentile of each row's `col` within the pooled values of the
    previous `lookback_days` days (strictly earlier days only). Rows in the
    first `lookback_days` days are dropped. Output: symbol, known_at_ns
    (=t, strictly increasing, last-wins dedupe), score.
    """
    df = pl.read_parquet(Path(frozen_dir) / f"{inst}.parquet").sort("t")
    days = df.get_column("day").unique().sort().to_list()
    pos = {d: i for i, d in enumerate(days)}
    eligible = set(days[lookback_days:])
    rows = []
    pools: dict[int, list[float]] = {}
    for d in eligible:
        i = pos[d]
        pools[d] = df.filter(
            pl.col("day").is_in(days[max(0, i - lookback_days) : i])
        )[col].to_list()
    sub = df.filter(pl.col("day").is_in(eligible)).sort("t")
    day_vals = sub["day"].to_list()
    t_vals = sub["t"].cast(pl.Int64).to_list()
    x_vals = sub[col].to_list()
    last_t = None
    for d, t, x in zip(day_vals, t_vals, x_vals):
        pool = pools[d]
        if not pool:
            continue
        score = sum(v <= x for v in pool) / len(pool)
        if t == last_t:
            rows[-1] = (t, score)  # last wins on equal t
        else:
            rows.append((t, score))
            last_t = t
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "symbol": [symbol] * len(rows),
            "known_at_ns": [r[0] for r in rows],
            "score": [r[1] for r in rows],
        },
        schema={"symbol": pl.Utf8, "known_at_ns": pl.Int64, "score": pl.Float64},
    ).write_parquet(out)
    return out


SECTION_MAP = REPO / "config" / "instruments-map.toml"


def ts_resolution(store, market: str, day: str, symbol: str) -> dict:
    """Timestamp granularity of the raw tape: share of whole-ms / whole-us
    timestamps and of inter-packet gaps below 500 us / 1 ms. With whole-ms
    timestamps the sim cannot resolve latencies below 1 ms (an order always
    activates at the next packet, >= 1 ms later). ``sql_datetime_grid`` =
    share of timestamps whose ms-of-second ends in 0/3/7 (MS SQL Server
    ``datetime`` rounding, 1/300 s ~ 3.33 ms): ~1.0 means the effective
    resolution is ~3.3 ms, so round trips below ~4 ms are not resolvable."""
    import numpy as np
    p = Path(store) / "raw_events" / f"market={market}" / f"date={day}" / "part-0.parquet"
    t = np.unique(pl.scan_parquet(p).filter(pl.col("symbol") == symbol)
                  .select(pl.col("ts_ns").cast(pl.Int64)).collect()["ts_ns"].to_numpy())
    d = np.diff(t)
    return {"day": day, "symbol": symbol, "packets": int(len(t)),
            "whole_ms": float(np.mean(t % 1_000_000 == 0)) if len(t) else np.nan,
            "whole_us": float(np.mean(t % 1_000 == 0)) if len(t) else np.nan,
            "gap_lt_500us": float(np.mean(d < 500_000)) if len(d) else np.nan,
            "gap_lt_1ms": float(np.mean(d < 1_000_000)) if len(d) else np.nan,
            "sql_datetime_grid": float(np.mean(np.isin((t // 1_000_000) % 10, (0, 3, 7))))
            if len(t) else np.nan,
            "min_gap_ms": float(d.min() / 1e6) if len(d) else np.nan}
