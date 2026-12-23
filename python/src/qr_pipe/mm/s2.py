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


VOL_PARAM_KEYS = frozenset({
    "vol_lambda_halflife_s", "vol_tau_ms", "vol_nowcast_ms",
    "vol_nowcast_cap", "vol_l1_off", "vol_l1_on", "vol_all_off",
    "vol_all_on", "vol_size_ref", "vol_gamma", "vol_risk_ticks",
    "deep_z", "deep_tau_ms", "deep_max_k", "deep_size",
})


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
    vol_file=None,
    vol=None,
    levels: int = 1,
    lead_family=None,
    lead_move_half_ticks: int = 1,
    lead_hold_ms: int = 200,
    lead_tick=None,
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

    `levels` quotes that many price levels per side (backup quotes one
    tick behind the top). `vol_file` points at the frozen-vol parquet
    written by `vol_signal`; `vol` is a dict of optional vol-policy
    knobs (see VOL_PARAM_KEYS), each emitted only when provided.
    `lead_family` (e.g. "CR") arms the lead
    trigger: per day the family's most-traded contract is added to the
    universe as a non-quoted lead; a >= `lead_move_half_ticks` half-tick
    lead mid move pulls the adverse-side top level for `lead_hold_ms`.
    With all defaults the emitted config is identical to before
    (levels/lead params only appear when enabled), so run hashes are
    unchanged.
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
    if vol_file is not None:
        params["vol_file"] = str(vol_file)
    if vol:
        unknown = set(vol) - VOL_PARAM_KEYS
        if unknown:
            raise ValueError(f"unknown vol params: {sorted(unknown)}")
        for k, v in vol.items():
            params[k] = v
    if int(levels) != 1:
        params["levels"] = int(levels)
    symbols = [symbol]
    if lead_family and int(lead_move_half_ticks) > 0:
        leads = lead_symbols_by_day(start or cfg.start or "",
                                    end or cfg.end or "",
                                    lead_family, market, cfg)
        if leads:
            lead_syms = sorted(set(leads.values()))
            symbols += lead_syms
            params["quote_symbols"] = [symbol]
            params["lead_symbols"] = leads
            params["lead_move_half_ticks"] = int(lead_move_half_ticks)
            params["lead_hold_ms"] = int(lead_hold_ms)
            params["lead_tick_size"] = int(lead_tick or tick)
    half = int(round(latency_us * 500))  # us -> ns, half of round trip
    if fees is None:
        fees = {"maker_bps": 0.0, "taker_bps": 0.45 if market == "fx" else 0.44}
    return {
        "store": str(store or cfg.store),
        "out": str(out or cfg.store / "sim"),
        "market": market,
        "start": start or cfg.start or "",
        "end": end or cfg.end or "",
        "symbols": symbols,
        "strategy": "mm_baseline",
        "params": params,
        "calendar": str(calendar or cfg.calendar),
        "section_map": str(cfg.section_map),
        "lot_sizes": {s: int(lot) for s in symbols},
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
        "symbol_max_position": {s: 4 * int(max_inventory) for s in symbols},
        "symbol_max_order_qty": {s: max(int(size), 100) for s in symbols},
        "markout_horizons_ns": [int(h) * 1_000_000 for h in horizons_ms],
    }


def lead_symbols_by_day(start: str, end: str, family: str = "CR",
                        market: str = "futures", cfg=None) -> dict:
    """Per trading day in [start, end], the ``family`` contract with the
    most own-date trades (msk_date == partition day; ties lexicographic).
    Days without a matching symbol are skipped."""
    from . import data, sample
    base = cfg or MMConfig()
    c = MMConfig(root=Path(base.root))
    c.market = market
    c.symbols = (family,)
    c.start, c.end, c.dates = start, end, None
    out = {}
    for day in data.trading_days(c):
        idx = sample.day_index(c, day, names=(family,))
        if idx.is_empty():
            continue
        own = idx.filter((pl.col("msk_date") == day) & (pl.col("n_trades") > 0))
        if own.is_empty():
            continue
        row = own.sort("n_trades", "symbol", descending=[True, False]).row(0, named=True)
        out[day] = row["symbol"]
    return out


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
        .when(pl.col("q_frac0") <= 0.25)
        .then(pl.lit("≤25%"))
        .when(pl.col("q_frac0") <= 0.5)
        .then(pl.lit("≤50%"))
        .when(pl.col("q_frac0") <= 0.75)
        .then(pl.lit("≤75%"))
        .when(pl.col("q_frac0") <= 0.9)
        .then(pl.lit("≤90%"))
        .when(pl.col("q_frac0") <= 0.99)
        .then(pl.lit("≤99%"))
        .otherwise(pl.lit(">99%"))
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
    qty-weighted mean. Cluster se = sqrt(sum_d (sum_i x_i - n_d*mean_g)^2)/n,
    mean_g = the group's own mean."""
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
        if stats["day_n"].sum() == 0:
            continue
        # cluster residuals around each GROUP's own mean (not the pooled one)
        stats = stats.with_columns(
            (pl.col("day_sum").sum().over(gkeys) / pl.col("day_n").sum().over(gkeys)).alias("_gmean")
        )
        agg = stats.group_by(gkeys).agg(
            pl.len().alias("n_days"),
            pl.col("day_n").sum().alias("n"),
            pl.col("day_sum").sum().alias("x_sum"),
            ((pl.col("day_sum") - pl.col("day_n") * pl.col("_gmean")) ** 2).sum().alias("ss"),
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
    if "symbol" in mk.columns and "symbol" in pos.columns:
        pos = pos.filter(pl.col("symbol") == mk["symbol"][0])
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


def vol_signal(frozen_dir, inst: str, symbol: str, out, mode: str = "ngb") -> Path:
    """Vol parquet for the mm_baseline vol policy.

    Reads the frozen NGBoost export {inst}.parquet (columns day, t,
    sigma2_trade, rv_hi, n_trades, RAW_lo/RAW_hi) and writes
    symbol/known_at_ns(=t)/score/hi/width where score = sigma2_trade
    (bp^2/trade), hi = rv_hi/n_trades, width = RAW_hi-RAW_lo.

    mode="tod" is the time-of-day CONTROL: score/hi are replaced by the
    expanding mean of sigma2_trade / (rv_hi/n) over rows in the same
    5-minute MSK bucket on STRICTLY EARLIER days (rows whose bucket has
    no earlier-day history are dropped); width is kept as-is.
    """
    if mode not in ("ngb", "tod"):
        raise ValueError(f"unknown vol mode {mode!r}")
    df = pl.read_parquet(Path(frozen_dir) / f"{inst}.parquet").sort("t")
    df = df.select(
        pl.col("t").cast(pl.Int64).alias("known_at_ns"),
        pl.col("day"),
        pl.col("sigma2_trade").alias("score"),
        (pl.col("rv_hi") / pl.col("n_trades")).alias("hi"),
        (pl.col("RAW_hi") - pl.col("RAW_lo")).alias("width"),
    ).drop_nulls()
    if mode == "tod":
        df = df.with_columns(
            (((pl.col("known_at_ns") + 3 * 3600 * 1_000_000_000)
              // (300 * 1_000_000_000)) % 288).alias("bucket")
        )
        per_day = (
            df.group_by("bucket", "day")
            .agg(
                pl.len().alias("n"),
                pl.col("score").mean().alias("ms"),
                pl.col("hi").mean().alias("mh"),
            )
            .sort("bucket", "day")
            .with_columns(
                (pl.col("ms") * pl.col("n")).alias("ws"),
                (pl.col("mh") * pl.col("n")).alias("wh"),
            )
            .with_columns(
                (pl.col("ws").cum_sum().over("bucket") - pl.col("ws")).alias("cs"),
                (pl.col("wh").cum_sum().over("bucket") - pl.col("wh")).alias("ch"),
                (pl.col("n").cum_sum().over("bucket") - pl.col("n")).alias("cn"),
            )
        )
        df = df.join(
            per_day.select(
                "bucket", "day", "cn",
                (pl.col("cs") / pl.col("cn")).alias("score_tod"),
                (pl.col("ch") / pl.col("cn")).alias("hi_tod"),
            ),
            on=["bucket", "day"],
        ).filter(pl.col("cn") > 0)
        df = df.with_columns(
            pl.col("score_tod").alias("score"),
            pl.col("hi_tod").alias("hi"),
        ).drop("bucket", "cn", "score_tod", "hi_tod")
    df = df.sort("known_at_ns").unique("known_at_ns", keep="last")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "symbol": [symbol] * df.height,
            "known_at_ns": df["known_at_ns"].to_list(),
            "score": df["score"].to_list(),
            "hi": df["hi"].to_list(),
            "width": df["width"].to_list(),
        },
        schema={"symbol": pl.Utf8, "known_at_ns": pl.Int64,
                "score": pl.Float64, "hi": pl.Float64, "width": pl.Float64},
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


def _tob_day(store: Path, market: str, day: str) -> pl.DataFrame:
    """top_of_book part-0 for one day: symbol, ts (Int64 ns), bid/ask px."""
    p = Path(store) / "top_of_book" / f"market={market}" / f"date={day}" / "part-0.parquet"
    empty = pl.DataFrame(schema={"symbol": pl.Utf8, "ts": pl.Int64,
                                 "bid_px": pl.Int64, "ask_px": pl.Int64})
    if not p.exists():
        return empty
    return (
        pl.read_parquet(p)
        .select("symbol", pl.col("ts_ns").cast(pl.Int64).alias("ts"),
                "bid_px", "ask_px")
        .sort("ts")
    )


def fill_contexts(mk: pl.DataFrame, run_dir, store, market: str,
                  lead_by_day=None, tick: int = 100_000,
                  lead_windows_ms=(10, 100, 1000)) -> pl.DataFrame:
    """Enrich a load_markouts frame with fill contexts.

    Adds: age_ms / age_bucket (fill vs order activation ts), level0_bucket
    (level qty at entry, lots), entry_depth (ticks between our order price
    and the same-side top_of_book best at activation-1ns; 0 = at best,
    1 = one behind), and for each w in lead_windows_ms the lead move
    lead_w{w} = s*(lead_mid(t-1ns) - lead_mid(t-w ms))/tick with bucket
    lead_w{w}_b in {"adverse","flat","favorable"} (negative = the lead
    moved against our fill). Lead columns need lead_by_day from
    lead_symbols_by_day; skipped when None.
    """
    run_dir, store = Path(run_dir), Path(store)
    orders = (
        pl.read_parquet(run_dir / "orders.parquet")
        .filter(pl.col("status") == "active")
        .unique(subset=["id"], keep="first")
        .select(
            pl.col("id").alias("order_id"),
            pl.col("ts_ns").alias("active_ts"),
            pl.col("symbol").alias("o_symbol"),
            pl.col("side").alias("o_side"),
            pl.col("price").alias("o_price"),
        )
    )
    out = mk.join(orders, on="order_id", how="left").with_columns(
        pl.int_range(0, pl.len()).alias("_i")
    )
    out = out.with_columns(
        (pl.col("ts_ns") - pl.col("active_ts")).alias("age_ns")
    ).with_columns(
        (pl.col("age_ns") / 1e6).alias("age_ms"),
        pl.when(pl.col("age_ns").is_null())
        .then(None)
        .when(pl.col("age_ns") < 100_000_000)
        .then(pl.lit("<100ms"))
        .when(pl.col("age_ns") < 1_000_000_000)
        .then(pl.lit("100ms-1s"))
        .when(pl.col("age_ns") < 10_000_000_000)
        .then(pl.lit("1-10s"))
        .otherwise(pl.lit(">10s"))
        .alias("age_bucket"),
        pl.when(pl.col("level0").is_null())
        .then(None)
        .when(pl.col("level0") <= 0)
        .then(pl.lit("0"))
        .when(pl.col("level0") <= 50)
        .then(pl.lit("1-50"))
        .when(pl.col("level0") <= 200)
        .then(pl.lit("51-200"))
        .when(pl.col("level0") <= 1000)
        .then(pl.lit("201-1000"))
        .otherwise(pl.lit(">1000"))
        .alias("level0_bucket"),
    )
    days = sorted(str(d) for d in out.get_column("day").unique().to_list())
    tob = {d: _tob_day(store, market, d) for d in days}
    tob = {d: f for d, f in tob.items() if f.height}
    # ---- entry depth: same-side TOB best at activation-1ns ----
    left = (
        out.filter(pl.col("active_ts").is_not_null())
        .select(
            "_i",
            pl.col("o_symbol").alias("sym"),
            pl.col("o_side").alias("oside"),
            pl.col("o_price"),
            (pl.col("active_ts") - 1).alias("ts"),
            pl.col("day").cast(pl.Utf8).alias("_day"),
        )
        .sort("ts")
    )
    parts = []
    for day, f in tob.items():
        sub = left.filter(pl.col("_day") == day)
        if sub.is_empty():
            continue
        parts.append(
            sub.join_asof(f, left_on="ts", right_on="ts",
                          by_left="sym", by_right="symbol",
                          check_sortedness=False)
        )
    if parts:
        depth = pl.concat(parts).select(
            "_i",
            pl.when(pl.col("oside") == "B")
            .then((pl.col("bid_px") - pl.col("o_price")) / tick)
            .otherwise((pl.col("o_price") - pl.col("ask_px")) / tick)
            .cast(pl.Int64)
            .alias("entry_depth"),
        )
        out = out.join(depth, on="_i", how="left")
    else:
        out = out.with_columns(pl.lit(None).cast(pl.Int64).alias("entry_depth"))
    # ---- lead moves per window ----
    if lead_by_day:
        left = out.select(
            "_i", pl.col("ts_ns").alias("ts"), "s",
            pl.col("day").cast(pl.Utf8).alias("_day"),
        ).sort("ts")
        lead_tob = {}
        for day, lead_sym in lead_by_day.items():
            f = tob.get(day)
            if f is None:
                continue
            lf = f.filter(pl.col("symbol") == lead_sym).select(
                "ts", ((pl.col("bid_px") + pl.col("ask_px")) / 2.0).alias("mid")
            )
            if lf.height:
                lead_tob[day] = lf
        # mid strictly before the fill
        now_parts = []
        for day, lf in lead_tob.items():
            sub = left.filter(pl.col("_day") == day).with_columns(
                (pl.col("ts") - 1).alias("tkey")
            ).sort("tkey")
            if sub.is_empty():
                continue
            now_parts.append(
                sub.join_asof(lf, left_on="tkey", right_on="ts")
                .select("_i", pl.col("mid").alias("mid_now"))
            )
        if now_parts:
            out = out.join(pl.concat(now_parts), on="_i", how="left")
        else:
            out = out.with_columns(pl.lit(None).cast(pl.Float64).alias("mid_now"))
        for w in lead_windows_ms:
            wcol, bcol = f"lead_w{w}", f"lead_w{w}_b"
            wparts = []
            for day, lf in lead_tob.items():
                sub = left.filter(pl.col("_day") == day).with_columns(
                    (pl.col("ts") - int(w) * 1_000_000).alias("tkey")
                ).sort("tkey")
                if sub.is_empty():
                    continue
                wparts.append(
                    sub.join_asof(lf, left_on="tkey", right_on="ts")
                    .select("_i", pl.col("mid").alias("mid_past"))
                )
            if wparts:
                out = out.join(pl.concat(wparts), on="_i", how="left")
                out = out.with_columns(
                    pl.when(pl.col("mid_now").is_null() | pl.col("mid_past").is_null())
                    .then(None)
                    .otherwise(
                        (pl.col("s") * (pl.col("mid_now") - pl.col("mid_past")) / tick)
                    )
                    .alias(wcol)
                ).with_columns(
                    pl.when(pl.col(wcol).is_null())
                    .then(None)
                    .when(pl.col(wcol) < 0)
                    .then(pl.lit("adverse"))
                    .when(pl.col(wcol) > 0)
                    .then(pl.lit("favorable"))
                    .otherwise(pl.lit("flat"))
                    .alias(bcol)
                ).drop("mid_past")
            else:
                out = out.with_columns(
                    pl.lit(None).cast(pl.Float64).alias(wcol),
                    pl.lit(None).cast(pl.Utf8).alias(bcol),
                )
        out = out.drop("mid_now")
    return out.drop("_i").sort("order_id")


_TOX_SCHEMA = {"context": pl.Utf8, "bucket": pl.Utf8, "n": pl.UInt32,
               "mo_ticks": pl.Float64, "diff_vs_all": pl.Float64, "t": pl.Float64}


def toxic_contexts(mk: pl.DataFrame, keys, h_ms: int, delta: float = 0.1,
                   t_min: float = 3.0, n_min: int = 500) -> pl.DataFrame:
    """Buckets whose day-clustered mean mo(h) is significantly worse than
    the overall mean: n >= n_min, mean - overall <= -delta ticks and
    (mean - overall)/se <= -t_min. Returns context/bucket/n/mo_ticks/
    diff_vs_all/t."""
    overall = markout_table(mk, kind="mo").filter(pl.col("horizon_ms") == h_ms)
    if overall.is_empty():
        return pl.DataFrame(schema=_TOX_SCHEMA)
    om = overall["mean"][0]
    rows = []
    for key in keys:
        t = markout_table(mk, by=(key,), kind="mo").filter(
            pl.col("horizon_ms") == h_ms)
        for r in t.iter_rows(named=True):
            diff = r["mean"] - om
            se = r["se"] or 0.0
            tstat = diff / se if se > 0 else (float("-inf") if diff < 0 else 0.0)
            if r["n"] >= n_min and diff <= -delta and tstat <= -t_min:
                rows.append({"context": key, "bucket": str(r[key]), "n": int(r["n"]),
                             "mo_ticks": float(r["mean"]), "diff_vs_all": float(diff),
                             "t": float(tstat)})
    if not rows:
        return pl.DataFrame(schema=_TOX_SCHEMA)
    return pl.DataFrame(rows).sort("diff_vs_all")
