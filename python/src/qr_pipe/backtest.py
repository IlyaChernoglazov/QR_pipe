"""Helpers for the CNYRUBF / CNYRUB_TOM backtest notebooks.

Thin loaders over the store partitions used by the funding-arb study:
packet top-of-book snapshots (features/bar=event) and the trade tape
(raw_events). Prices are returned in float units (fixed-point 1e8 in the
store).
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import polars as pl

SCALE = 100_000_000.0
MSK = "Europe/Moscow"
SECOND = 1_000_000_000


def packet_book(store: Path | str, market: str, day: str, symbol: str) -> pl.DataFrame:
    """Per-packet top of book for one symbol-day (ts MSK, float prices)."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    fp = (
        Path(store)
        / "features"
        / "bar=event"
        / f"market={market}"
        / f"date={day}"
        / "part-0.parquet"
    )
    if not fp.exists():
        raise FileNotFoundError(f"packet features missing: {fp}")
    table = ds.dataset(str(fp), format="parquet").to_table(
        columns=["ts_ns", "phase", "tradable", "bid_px", "ask_px", "n_events"],
        filter=pc.field("symbol") == symbol,
    )
    df = pl.from_arrow(table).sort("ts_ns")
    return df.with_columns(
        pl.col("ts_ns").dt.cast_time_unit("us").dt.convert_time_zone(MSK).alias("ts"),
        (pl.col("bid_px") / SCALE).alias("bid"),
        (pl.col("ask_px") / SCALE).alias("ask"),
    ).with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))


def trade_tape(store: Path | str, market: str, day: str, symbol: str) -> pl.DataFrame:
    """Executed prints for one symbol-day (ts MSK, float price, qty)."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    fp = (
        Path(store)
        / "raw_events"
        / f"market={market}"
        / f"date={day}"
        / "part-0.parquet"
    )
    if not fp.exists():
        raise FileNotFoundError(f"raw_events missing: {fp}")
    table = ds.dataset(str(fp), format="parquet").to_table(
        columns=["ts_ns", "trade_price", "volume", "side"],
        filter=(pc.field("symbol") == symbol) & pc.field("trade_price").is_valid(),
    )
    df = pl.from_arrow(table).sort("ts_ns")
    return df.with_columns(
        pl.col("ts_ns").dt.cast_time_unit("us").dt.convert_time_zone(MSK).alias("ts"),
        (pl.col("trade_price") / SCALE).alias("price"),
    )


def parse_msk(value) -> dt.datetime:
    """ISO timestamp (+03:00 str, or already-parsed datetime) -> naive MSK."""
    if isinstance(value, dt.datetime):
        return value.replace(tzinfo=None)
    return dt.datetime.fromisoformat(value).replace(tzinfo=None)


def in_funding_window(ts: pl.Expr, row: dict) -> pl.Expr:
    """Boolean mask: ts inside the row's funding window minus breaks."""
    ts = ts.dt.replace_time_zone(None)
    start = parse_msk(row["window_start"])
    end = parse_msk(row["window_end"])
    mask = (ts >= start) & (ts < end)
    for lo, hi in row.get("excluded") or []:
        lo, hi = parse_msk(lo), parse_msk(hi)
        mask &= ~((ts >= lo) & (ts < hi))
    return mask


def minute_last(df: pl.DataFrame, value: str, ts: str = "ts") -> pl.DataFrame:
    """Last value per calendar minute of a ts-sorted frame."""
    return (
        df.with_columns(pl.col(ts).dt.truncate("1m").alias("minute"))
        .group_by("minute")
        .agg(pl.last(value))
        .sort("minute")
    )


def mid_returns(
    mids: pl.DataFrame,
    grid_ns: int = 100 * 1_000_000,
    grid: pl.Series | None = None,
) -> pl.DataFrame:
    """Mid sampled on a regular grid + log returns (asof back-fill).

    Pass an explicit `grid` (e.g. a shared range across two instruments) so
    the returned `t` values are directly joinable.
    """
    mids = mids.with_columns(pl.col("ts").dt.cast_time_unit("us"))
    if grid is None:
        ts = mids["ts"].to_list()
        if not ts:
            return pl.DataFrame({"t": [], "mid": [], "ret": []})
        grid = pl.datetime_range(
            ts[0], ts[-1], interval=f"{grid_ns // 1_000_000}ms", eager=True
        )
    frame = pl.DataFrame({"t": grid}).sort("t")
    sampled = frame.join_asof(
        mids.select("ts", "mid").sort("ts"), left_on="t", right_on="ts"
    ).drop_nulls("mid")
    return sampled.with_columns(pl.col("mid").log().diff().alias("ret"))


# ---------------------------------------------------------------------------
# pair_twap interactive backtest helpers (backtest.ipynb)
# ---------------------------------------------------------------------------

_REPO = Path(__file__).resolve().parents[3]
_STORE = Path(r"C:/QR_pipe/store")
_CALENDAR = Path(r"C:/QR_pipe/moex_schedule.json")
_FUNDING_CNYRUBF = _REPO / "config" / "funding" / "CNYRUBF.json"
_FUNDING_TOM_CARRY = _REPO / "config" / "funding" / "CNYRUB_TOM_carry.json"
_SETTLEMENT_CNY = _REPO / "config" / "settlement" / "CNY.json"
_LOT_CNY = {"CNYRUBF": 1000, "CNYRUB_TOM": 1}
_MSK_TZ = dt.timezone(dt.timedelta(hours=3))


def _msklit(value: dt.datetime) -> pl.Expr:
    """Python datetime -> literal matching the ns/Europe-Moscow ts columns."""
    return (
        pl.lit(value)
        .dt.cast_time_unit("ns")
        .dt.convert_time_zone("Europe/Moscow")
    )


def pair_config(
    start: str,
    end: str,
    *,
    size_lots: int = 100,
    edge: float = 0.003,
    quote: str = "both",
    hedge: str = "market",
    prior: str = "none",
    prior_lag_days: int = 7,
    prior_until: str = "18:45:00",
    carry: bool = True,
    tom_roll: str = "swap",
    max_exposure_lots: int | None = None,
    latency_ms: float = 1.0,
    queue_position: float = 1.0,
    hysteresis: float = 0.5,
    trade_start: str = "10:05:00",
    trade_end: str = "18:45:00",
    fees: dict | None = None,
    **params,
) -> dict:
    """Config dict for sim.run() of a two-leg pair_twap CNYRUBF/CNYRUB_TOM run.

    quote: "both" | "F" | "TOM" -- which leg is maker-quoted (the other leg
    is only traded by taker hedges). carry=True carries positions overnight
    (no EOD unwind); daily results are then unrealized MTM. max_exposure_lots
    None means no position limit at all. tom_roll="swap" charges a TOM
    position carried overnight the TOD/TOM swap points of the day plus a
    0.06 bps swap commission (the physical cost of rolling via swap / TOD
    sale); tom_roll="none" is the free mid-marked roll.
    """
    if quote not in ("both", "F", "TOM"):
        raise ValueError(f"quote must be both/F/TOM, got {quote!r}")
    if hedge not in ("market", "ioc", "passive"):
        raise ValueError(f"invalid hedge {hedge!r}")
    if prior not in ("none", "d_implied", "swaprate"):
        raise ValueError(f"invalid prior {prior!r}")
    if tom_roll not in ("swap", "none"):
        raise ValueError(f"invalid tom_roll {tom_roll!r}")
    lat = int(latency_ms * 1_000_000)
    legs = [
        {"symbol": "CNYRUBF", "tick": 0.001},
        {"symbol": "CNYRUB_TOM", "tick": 0.0005},
    ]
    if quote == "F":
        legs[1]["quote"] = False
    elif quote == "TOM":
        legs[0]["quote"] = False
    p = {
        "size": int(size_lots) * 1000,
        "twap_start": "10:00:00",
        "trade_start": trade_start,
        "trade_end": trade_end,
        "unwind_at_end": not carry,
        "hedge": hedge,
        "legs": legs,
        "mode": "maker",
        "edge": edge,
        "requote_hysteresis_ticks": hysteresis,
        "prior": prior,
        "prior_lag_days": int(prior_lag_days),
        "prior_until": prior_until,
    }
    if max_exposure_lots is not None:
        p["max_exposure"] = int(max_exposure_lots) * 1000
    p.update(params)
    return {
        "store": str(_STORE),
        "out": str(_STORE),
        "market": "futures",
        "start": start,
        "end": end,
        "symbols": ["CNYRUBF", "CNYRUB_TOM"],
        "strategy": "pair_twap",
        "calendar": str(_CALENDAR),
        "section_map": str(_REPO / "config" / "instruments-map.toml"),
        "order_latency_ns": lat,
        "cancel_latency_ns": lat,
        "md_latency_ns": lat,
        "fill_latency_ns": lat,
        "flatten": "none",
        "bar": "1s",
        "symbol_markets": {"CNYRUB_TOM": "fx"},
        "lot_sizes": {"CNYRUBF": 1000},
        "symbol_qty_step": {"CNYRUB_TOM": 1000},
        "symbol_max_position": {"CNYRUBF": 1_000_000_000, "CNYRUB_TOM": 1_000_000_000},
        "symbol_max_order_qty": {"CNYRUBF": 100, "CNYRUB_TOM": 100000},
        "funding": {
            "CNYRUBF": str(_FUNDING_CNYRUBF),
            **(
                {"CNYRUB_TOM": str(_FUNDING_TOM_CARRY)}
                if tom_roll == "swap"
                else {}
            ),
        },
        **(
            {"funding_fee_bps": {"CNYRUB_TOM": 0.06}}
            if tom_roll == "swap"
            else {}
        ),
        "queue_position": queue_position,
        "fees": fees
        or {
            "futures": {"maker_bps": 0.0, "taker_bps": 0.44},
            "fx": {"maker_bps": 0.0, "taker_bps": 0.45},
        },
        "params": p,
    }


def swap_carry_config(
    start: str,
    end: str,
    *,
    carry_cny: int = 10_000_000,
    min_edge: float = 0.0005,
    funding_k1: float = 0.0,
    db_forecast: float = 0.0,
    basis_start: str = "10:00:00",
    basis_end: str = "18:45:00",
    decide_at: str = "17:15:00",
    flat_by: str = "17:40:00",
    roll_by: str = "18:30:00",
    max_vd_span: int = 1,
    allow_reverse: bool = False,
    entry: str = "tom",
    trap: bool = True,
    trap_offset: float = 0.001,
    trap_requote_ticks: int = 1,
    trap_scalp: bool = False,
    trap_use_inventory: bool = True,
    trap_start: str = "10:00:00",
    trap_end: str = "17:50:00",
    max_child_cny: int = 2_000_000,
    slice_ns: int = 5_000_000_000,
    latency_ms: float = 1.0,
    queue_position: float = 1.0,
    swap_fee_bps: float = 0.08,
    fees: dict | None = None,
    **params,
) -> dict:
    """Config dict for sim.run() of a swap_carry physical CNY carry run.

    Universe: CNYRUBF (perp hedge) + the CNYRUB spot group (TOD/TOM/swap),
    physically booked by value date via config/settlement/CNY.json.

    Each day at `decide_at` the strategy computes edge = f_hat - swap_price
    - E[dB]: f_hat is the intraday time-weighted (CNYRUBF - CNYRUB_TOM) basis
    over [basis_start, basis_end) minus `funding_k1` (the observable part of
    the day's funding), E[dB] = `db_forecast`. edge > min_edge buys
    `carry_cny` CNY via TOM (or via the swap trap with entry="tod_swap") and
    shorts the perp; edge < -min_edge with allow_reverse does the mirror.
    CNY due today is flattened via TOD by `flat_by` when the target is flat,
    else rolled through the swap before `roll_by` (never into a value-date
    gap longer than max_vd_span days -- kills the Friday/points carry).

    While `trap` is on, a passive swap BID rests at (TOM-TOD parity mid -
    trap_offset) inside [trap_start, trap_end) against deliverable CNY --
    a fill is a roll priced below parity. trap_scalp additionally posts the
    resale offer at parity after each fill.

    swap_fee_bps: MOEX TOD/TOM swap commission as bps of the CNY notional
    (~0.0007 RUB/1000 CNY ~= 0.08 bps), charged on both sides.
    """
    if entry not in ("tom", "tod_swap"):
        raise ValueError(f"invalid entry {entry!r}")
    lat = int(latency_ms * 1_000_000)
    fx = ["CNY000000TOD", "CNYRUB_TOM", "CNYRUBTODTOM"]
    p = {
        "perp": "CNYRUBF",
        "group": "CNYRUB",
        "carry_cny": int(carry_cny),
        "allow_reverse": bool(allow_reverse),
        "min_edge": float(min_edge),
        "funding_k1": float(funding_k1),
        "db_forecast": float(db_forecast),
        "basis_start": basis_start,
        "basis_end": basis_end,
        "decide_at": decide_at,
        "flat_by": flat_by,
        "roll_by": roll_by,
        "max_vd_span": int(max_vd_span),
        "trap": bool(trap),
        "trap_offset": float(trap_offset),
        "trap_requote_ticks": int(trap_requote_ticks),
        "trap_scalp": bool(trap_scalp),
        "trap_use_inventory": bool(trap_use_inventory),
        "trap_start": trap_start,
        "trap_end": trap_end,
        "entry": entry,
        "max_child_cny": int(max_child_cny),
        "slice_ns": int(slice_ns),
    }
    p.update(params)
    return {
        "store": str(_STORE),
        "out": str(_STORE),
        "market": "futures",
        "start": start,
        "end": end,
        "symbols": ["CNYRUBF"] + fx,
        "strategy": "swap_carry",
        "calendar": str(_CALENDAR),
        "section_map": str(_REPO / "config" / "instruments-map.toml"),
        "order_latency_ns": lat,
        "cancel_latency_ns": lat,
        "md_latency_ns": lat,
        "fill_latency_ns": lat,
        "flatten": "none",
        "bar": "1s",
        "symbol_markets": {s: "fx" for s in fx},
        "lot_sizes": {"CNYRUBF": 1000},
        "symbol_qty_step": {
            "CNY000000TOD": 1000,
            "CNYRUB_TOM": 1000,
            "CNYRUBTODTOM": 100_000,
        },
        "symbol_max_position": {s: 1_000_000_000 for s in ["CNYRUBF"] + fx},
        "symbol_max_order_qty": {
            "CNYRUBF": 500,
            "CNY000000TOD": 1_000_000,
            "CNYRUB_TOM": 1_000_000,
            "CNYRUBTODTOM": 1_000_000,
        },
        "spot_groups": {
            "CNYRUB": {
                "tod": "CNY000000TOD",
                "tom": "CNYRUB_TOM",
                "swap": "CNYRUBTODTOM",
                "settlement": str(_SETTLEMENT_CNY),
                "on_delivery": "record",
            }
        },
        "funding": {"CNYRUBF": str(_FUNDING_CNYRUBF)},
        "queue_position": queue_position,
        "fees": fees
        or {
            "futures": {"maker_bps": 0.0, "taker_bps": 0.44},
            "fx": {"maker_bps": 0.0, "taker_bps": 0.45},
        },
        "symbol_fees": {
            "CNYRUBTODTOM": {"maker_bps": swap_fee_bps, "taker_bps": swap_fee_bps}
        },
        "params": p,
    }


def run_variants(configs: dict, workers: int = 3, reuse: bool = True) -> dict:
    """Run {name: config} in parallel via sim.run, returning {name: run_dir}.

    reuse=True makes an identical config return its existing run directory
    instantly (the run fingerprint covers config + model version only, so
    pass reuse=False after changing the strategy CODE).
    """
    import time
    from concurrent.futures import ThreadPoolExecutor

    from . import sim

    def work(item):
        name, cfg = item
        t0 = time.time()
        print(f"[{name}] start", flush=True)
        try:
            d = sim.run(cfg, reuse=reuse)
            print(f"[{name}] done {time.time() - t0:.0f}s -> {d}", flush=True)
            return name, d
        except Exception:
            print(f"[{name}] FAILED after {time.time() - t0:.0f}s", flush=True)
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(work, configs.items()))


def _load_tables(run_dir):
    out = {}
    for name in (
        "fills", "orders", "positions", "strategy_log", "funding", "deliveries"
    ):
        fp = Path(run_dir) / f"{name}.parquet"
        if fp.exists():
            df = pl.read_parquet(fp)
            out[name] = (
                df.with_columns(
                    pl.from_epoch("ts_ns", time_unit="ns")
                    .dt.convert_time_zone(MSK)
                    .alias("ts")
                )
                if "ts_ns" in df.columns
                else df
            )
    import json as _json

    out["summary"] = _json.loads(
        (Path(run_dir) / "summary.json").read_text(encoding="utf-8")
    )
    return out


def _log_ids(slog, kind: str) -> set:
    """Order ids recorded in strategy_log `kind` rows (text 'id=N')."""
    if slog is None:
        return set()
    return set(
        slog.filter(pl.col("kind") == kind)
        .select(pl.col("text").str.extract(r"id=(\d+)").cast(pl.Int64).alias("id"))
        .drop_nulls()["id"]
        .to_list()
    )


def _cny() -> pl.Expr:
    """Base-CNY volume of fill rows: qty * per-symbol lot."""
    return (
        pl.when(pl.col("symbol") == "CNYRUBF")
        .then(pl.col("qty") * _LOT_CNY["CNYRUBF"])
        .otherwise(pl.col("qty") * _LOT_CNY["CNYRUB_TOM"])
        .alias("cny")
    )


def _daily_net(pos: pl.DataFrame, mark_time: str) -> pl.DataFrame:
    """Per-day net summed over symbols at the last row <= mark_time (MSK)."""
    hh, mm = map(int, mark_time.split(":"))
    w = pos.filter(
        (pl.col("ts").dt.hour() < hh)
        | ((pl.col("ts").dt.hour() == hh) & (pl.col("ts").dt.minute() <= mm))
    )
    last = (
        w.sort("ts")
        .group_by([pl.col("ts").dt.date().alias("day"), "symbol"])
        .agg(pl.col("pnl_net").last())
    )
    return (
        last.group_by("day")
        .agg(pl.col("pnl_net").sum())
        .sort("day")
        .with_columns(
            pl.col("pnl_net").diff().fill_null(pl.col("pnl_net")).alias("d_net")
        )
    )


def _trade_days(pos: pl.DataFrame, start: str | None, end: str | None) -> list:
    """Trading days inside [start, end]: weekdays where both symbols have rows.

    The run emits positions from the last trading day before `start` (warm-up
    mark) and carries MTM rows over weekends; those are not trading days.
    """
    days = (
        pos.select(pl.col("ts").dt.date().alias("day"), "symbol")
        .unique()
        .group_by("day")
        .agg(pl.col("symbol").n_unique().alias("n"))
        .filter(pl.col("n") >= 2)
        .sort("day")["day"]
        .to_list()
    )
    days = [d for d in days if d.weekday() < 5]
    if start:
        d0 = dt.date.fromisoformat(start)
        days = [d for d in days if d >= d0]
    if end:
        d1 = dt.date.fromisoformat(end)
        days = [d for d in days if d <= d1]
    return days


def _daily_attribution(
    t: dict,
    mark_time: str,
    start: str | None,
    end: str | None,
    lots: dict | None = None,
    fund_map: dict | None = None,
) -> pl.DataFrame:
    """Per trading day PnL attribution.

    Columns: day, pnl_trades (fills at mark-to-fill price, minus their fees),
    pnl_inventory (previous-mark position x mark-to-mark drift), funding_perp,
    funding_tom, net (positions pnl_net diff between consecutive trading-day
    marks), resid. Funding rows are attributed to the mark window containing
    their ts -- the 18:50 accrual lands after the 18:45 mark, so day d's
    funding shows up in day d+1, exactly as the pnl_net diff sees it.

    `lots`: {symbol: CNY per qty unit}; `fund_map`: {symbol: output column}
    for funding.parquet rows (defaults cover the F/TOM pair runs).
    """
    lots = lots or dict(_LOT_CNY)
    fund_map = fund_map or {
        "CNYRUBF": "funding_perp",
        "CNYRUB_TOM": "funding_tom",
    }
    pos, fills, funding = t["positions"], t["fills"], t.get("funding")
    hh, mm = map(int, mark_time.split(":"))
    w = pos.filter(
        (pl.col("ts").dt.hour() < hh)
        | ((pl.col("ts").dt.hour() == hh) & (pl.col("ts").dt.minute() <= mm))
    )
    marks = (
        w.sort("ts")
        .group_by([pl.col("ts").dt.date().alias("day"), "symbol"])
        .agg(
            pl.col("ts").last().alias("m_ts"),
            pl.col("position").last().alias("m_pos"),
            pl.col("mid").last().alias("m_mid"),
            pl.col("pnl_net").last().alias("m_net"),
            pl.col("funding").last().alias("m_fund"),
        )
    )
    days_all = _trade_days(pos, None, None)
    scope = set(_trade_days(pos, start, end))
    mk = {
        (r["day"], r["symbol"]): r
        for r in marks.iter_rows(named=True)
    }
    lot = lots
    rows = []
    prev = None
    for day in days_all:
        cur = {s: mk.get((day, s)) for s in lot}
        if day in scope:
            rec = {"day": day, "pnl_trades": 0.0, "pnl_inventory": 0.0,
                   "net": 0.0, **{c: 0.0 for c in fund_map.values()}}
            for sym, m in cur.items():
                if m is None:
                    continue
                p = prev.get(sym) if prev else None
                t0 = p["m_ts"] if p else None
                fl = fills.filter(
                    pl.col("symbol") == sym,
                    pl.col("ts") <= m["m_ts"],
                    *( [pl.col("ts") > t0] if t0 is not None else [] ),
                )
                sgn = pl.when(pl.col("side") == "B").then(1.0).otherwise(-1.0)
                fee = pl.col("fee") if "fee" in fl.columns else pl.lit(0.0)
                tr = fl.select(
                    (
                        sgn
                        * pl.col("qty")
                        * lot[sym]
                        * (m["m_mid"] - pl.col("price") / 1e8)
                        - fee
                    )
                    .sum()
                    .alias("v")
                )["v"][0]
                rec["pnl_trades"] += float(tr or 0.0)
                if p:
                    rec["pnl_inventory"] += float(
                        p["m_pos"] * lot[sym] * (m["m_mid"] - p["m_mid"])
                    )
                    rec["net"] += float(
                        (m["m_net"] - m["m_fund"]) - (p["m_net"] - p["m_fund"])
                    )
                else:
                    rec["net"] += float(m["m_net"] - m["m_fund"])
            if funding is not None:
                fw = funding.with_columns(
                    (pl.col("amount") - pl.col("fee")).alias("amt")
                    if "fee" in funding.columns
                    else pl.col("amount").alias("amt")
                ).filter(pl.col("trading_day") == str(day))
                for sym, col in fund_map.items():
                    rec[col] = float(
                        fw.filter(pl.col("symbol") == sym)["amt"].sum()
                    )
                # the swap commission sits in positions.fees (inside the
                # adj delta), so the net delta needs the amount part only
                rec["net"] += float(fw["amount"].sum())
            rec["resid"] = rec["net"] - (
                rec["pnl_trades"]
                + rec["pnl_inventory"]
                + sum(rec[c] for c in fund_map.values())
            )
            rows.append(rec)
        prev = cur
    return pl.DataFrame(rows)


def metrics(
    runs: dict,
    mark_time: str = "18:45",
    start: str | None = None,
    end: str | None = None,
) -> pl.DataFrame:
    """Per-variant summary: pnl components, daily stats, volumes, positions.

    `runs` is {name: run_dir}. Daily net is unrealized MTM at mark_time MSK:
    fx closes 19:00 while FORTS trades to 23:50, so an end-of-calendar-day
    mark would pair a stale TOM mid with a fresh F mid; at 18:45 both books
    are still open. Daily stats (days/days+/d_mean/d_sd/t/max_dd) and `net`
    cover only trading days inside [start, end]: `net` is the sum of the
    daily attribution, i.e. equals the end of the cumulative curve and
    pnl_trades + pnl_inventory + funding_perp + funding_tom. `net_engine_end`
    is the engine's raw end-of-run pnl_net -- it additionally contains the
    last evening's tail where F keeps trading to 23:50 while TOM is frozen
    (artificial MTM). funding_perp/funding_tom are attributed to their
    funding.parquet trading_day, net of the swap commission.
    """
    import numpy as np

    rows = []
    for name, d in runs.items():
        t = _load_tables(Path(d))
        s = t["summary"]
        fills = t["fills"]
        slog = t.get("strategy_log")
        hedge_ids = _log_ids(slog, "hedge") | _log_ids(slog, "fill_hedge")
        unwind_ids = _log_ids(slog, "unwind")
        entry_ids = _log_ids(slog, "entry_send")
        vol = fills.with_columns(_cny())
        hedge_v = vol.filter(pl.col("order_id").is_in(list(hedge_ids)))
        unwind_v = vol.filter(pl.col("order_id").is_in(list(unwind_ids)))
        tagged = hedge_ids | unwind_ids | entry_ids
        maker_v = vol.filter(pl.col("maker") & ~pl.col("order_id").is_in(list(tagged)))
        crossed_v = vol.filter(
            ~pl.col("maker") & ~pl.col("order_id").is_in(list(tagged))
        )
        daily = _daily_attribution(t, mark_time, start, end)
        resid_max = (
            float(daily["resid"].abs().max()) if len(daily) else 0.0
        )
        print(f"[{name}] attribution max|resid| = {resid_max:.1f} RUB")
        pnl = daily["net"].to_numpy()
        cum = pnl.cumsum()
        dd = float((cum - np.maximum.accumulate(cum)).min()) if len(cum) else 0.0
        pos_f = t["positions"].filter(pl.col("symbol") == "CNYRUBF")
        funding = t.get("funding")

        rows.append(
            {
                "run": name,
                "gross": round(s["pnl_gross"], 0),
                "fees": round(s["fees"], 0),
                "funding": round(
                    float(funding["amount"].sum()) if funding is not None else 0.0, 0
                ),
                "funding_perp": round(float(daily["funding_perp"].sum()), 0),
                "funding_tom": round(float(daily["funding_tom"].sum()), 0),
                "net": round(float(daily["net"].sum()), 0),
                "net_engine_end": round(s["pnl_net"], 0),
                "pnl_trades": round(float(daily["pnl_trades"].sum()), 0),
                "pnl_inventory": round(float(daily["pnl_inventory"].sum()), 0),
                "days": len(pnl),
                "days+": int((pnl > 0).sum()) if len(pnl) else 0,
                "d_mean": round(float(pnl.mean()), 0) if len(pnl) else 0.0,
                "d_sd": round(float(pnl.std()), 0) if len(pnl) else 0.0,
                "t": (
                    round(float(pnl.mean() / pnl.std() * len(pnl) ** 0.5), 2)
                    if len(pnl) and pnl.std() > 0
                    else None
                ),
                "max_dd": round(dd, 0),
                "maker_vol_m": round(float(maker_v["cny"].sum()) / 1e6, 1),
                "hedge_vol_m": round(float(hedge_v["cny"].sum()) / 1e6, 1),
                "crossed_vol_m": round(float(crossed_v["cny"].sum()) / 1e6, 1),
                "unwind_vol_m": round(float(unwind_v["cny"].sum()) / 1e6, 1),
                "orders": s["n_orders"],
                "max_abs_pair_m": round(
                    float(pos_f["position"].abs().max() * 1000) / 1e6, 1
                ),
                "last_pair_m": round(float(pos_f["position"][-1] * 1000) / 1e6, 2),
            }
        )
    return pl.DataFrame(rows)


_SWAP_CARRY_LOTS = {
    "CNYRUBF": 1000.0,
    "CNY000000TOD": 1.0,
    "CNYRUB_TOM": 1.0,
    "CNYRUBTODTOM": 1.0,
}


def swap_carry_metrics(
    runs: dict,
    mark_time: str = "18:45",
    start: str | None = None,
    end: str | None = None,
) -> pl.DataFrame:
    """Per-variant summary for swap_carry runs (physical CNY carry).

    Same daily MTM attribution as metrics() but with the four-leg universe:
    every symbol's fills/marks count into pnl_trades/pnl_inventory, perp
    funding is the only funding column. Extra columns: per-leg traded CNY
    volume, trap fills (passive swap bids hit), decided long/short days,
    forced deliveries (CNY still due at day end -- should be 0).
    """
    import numpy as np

    fund_map = {"CNYRUBF": "funding_perp"}
    rows = []
    for name, d in runs.items():
        t = _load_tables(Path(d))
        s = t["summary"]
        fills = t["fills"]
        slog = t.get("strategy_log")
        deliveries = t.get("deliveries")
        funding = t.get("funding")
        vol = fills.with_columns(
            (
                pl.col("qty")
                * pl.col("symbol")
                .replace_strict(_SWAP_CARRY_LOTS, default=1.0)
            ).alias("cny")
        )
        leg_v = {
            leg: float(
                vol.filter(pl.col("symbol") == sym)["cny"].sum()
            )
            / 1e6
            for leg, sym in (
                ("perp", "CNYRUBF"),
                ("tod", "CNY000000TOD"),
                ("tom", "CNYRUB_TOM"),
                ("swap", "CNYRUBTODTOM"),
            )
        }
        trap_fills = (
            slog.filter(pl.col("kind") == "trap_fill") if slog is not None
            else pl.DataFrame()
        )
        decided = (
            slog.filter(pl.col("kind") == "decide")["value"].to_list()
            if slog is not None
            else []
        )
        daily = _daily_attribution(
            t, mark_time, start, end,
            lots=_SWAP_CARRY_LOTS, fund_map=fund_map,
        )
        resid_max = (
            float(daily["resid"].abs().max()) if len(daily) else 0.0
        )
        print(f"[{name}] attribution max|resid| = {resid_max:.1f} RUB")
        pnl = daily["net"].to_numpy()
        cum = pnl.cumsum()
        dd = float((cum - np.maximum.accumulate(cum)).min()) if len(cum) else 0.0
        pos_f = t["positions"].filter(pl.col("symbol") == "CNYRUBF")

        rows.append(
            {
                "run": name,
                "gross": round(s["pnl_gross"], 0),
                "fees": round(s["fees"], 0),
                "funding": round(
                    float(funding["amount"].sum())
                    if funding is not None else 0.0, 0
                ),
                "net": round(float(daily["net"].sum()), 0),
                "net_engine_end": round(s["pnl_net"], 0),
                "pnl_trades": round(float(daily["pnl_trades"].sum()), 0),
                "pnl_inventory": round(float(daily["pnl_inventory"].sum()), 0),
                "funding_perp": round(float(daily["funding_perp"].sum()), 0),
                "days": len(pnl),
                "days+": int((pnl > 0).sum()) if len(pnl) else 0,
                "d_mean": round(float(pnl.mean()), 0) if len(pnl) else 0.0,
                "d_sd": round(float(pnl.std()), 0) if len(pnl) else 0.0,
                "t": (
                    round(float(pnl.mean() / pnl.std() * len(pnl) ** 0.5), 2)
                    if len(pnl) and pnl.std() > 0
                    else None
                ),
                "max_dd": round(dd, 0),
                "days_long": int(sum(1 for v in decided if v > 0)),
                "days_short": int(sum(1 for v in decided if v < 0)),
                "days_flat": int(sum(1 for v in decided if v == 0)),
                "perp_vol_m": round(leg_v["perp"], 1),
                "tod_vol_m": round(leg_v["tod"], 1),
                "tom_vol_m": round(leg_v["tom"], 1),
                "swap_vol_m": round(leg_v["swap"], 1),
                "trap_fills": len(trap_fills),
                "trap_cny_m": round(
                    float(trap_fills["value"].abs().sum()) / 1e6
                    if len(trap_fills) else 0.0, 1
                ),
                "deliveries": int(s.get("deliveries") or 0),
                "delivered_m": round(
                    float(deliveries["cny"].abs().sum()) / 1e6
                    if deliveries is not None and len(deliveries) else 0.0, 1
                ),
                "orders": s["n_orders"],
                "max_abs_perp_m": round(
                    float(pos_f["position"].abs().max() * 1000) / 1e6, 1
                ),
            }
        )
    return pl.DataFrame(rows)


def plot_overview(
    runs: dict,
    mark_time: str = "18:45",
    start: str | None = None,
    end: str | None = None,
):
    """Cumulative daily net, daily net bars, pair position per variant.

    Daily marks use mark_time MSK (see metrics() docstring); only trading
    days inside [start, end] are plotted. Pair position
    = CNYRUBF position x lot (solid); dashed = net CNY exposure incl. TOM.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        3, 1, figsize=(15, 10), sharex=False, gridspec_kw={"hspace": 0.3}
    )
    per = {}
    for name, d in runs.items():
        t = _load_tables(Path(d))
        per[name] = t
        daily = _daily_attribution(t, mark_time, start, end)
        per[name + "\0daily"] = daily
        axes[0].plot(
            daily["day"].to_list(), daily["net"].cum_sum().to_list(),
            lw=1.0, label=name,
        )
        pos_f = (
            t["positions"]
            .filter(pl.col("symbol") == "CNYRUBF")
            .select("ts", "position")
            .sort("ts")
            .group_by_dynamic("ts", every="1m")
            .agg(pl.col("position").last())
        )
        axes[2].step(
            pos_f["ts"], pos_f["position"] * 1000, where="post", lw=0.8, label=name
        )
        pos_t = (
            t["positions"]
            .filter(pl.col("symbol") == "CNYRUB_TOM")
            .select("ts", "position")
            .sort("ts")
        )
        joined = pos_f.join_asof(pos_t, on="ts", suffix="_t")
        axes[2].step(
            joined["ts"],
            joined["position"] * 1000 + joined["position_t"],
            where="post", lw=0.6, ls="--", alpha=0.7,
        )
    dailys = {n: v for n, v in per.items() if n.endswith("\0daily")}
    per = {n: v for n, v in per.items() if not n.endswith("\0daily")}
    all_days = sorted(
        {day for d in dailys.values() for day in d["day"].to_list()}
    )
    idx = list(range(len(all_days)))
    width = 0.8 / max(1, len(per))
    comp_cols = ["pnl_trades", "pnl_inventory", "funding_perp", "funding_tom"]
    comp_colours = ["#4c9be0", "#e0a04c", "#5cb85c", "#b05cb8"]
    for k, n in enumerate(per):
        daily = dailys[n + "\0daily"]
        for ci, (col, colour) in enumerate(zip(comp_cols, comp_colours)):
            vals = dict(zip(daily["day"].to_list(), daily[col].to_list()))
            pos_bottoms, neg_bottoms = [], []
            for day in all_days:
                row = daily.filter(pl.col("day") == day)
                pb = sum(
                    max(0.0, float(row[c][0]))
                    for c in comp_cols[:ci]
                    if len(row)
                )
                nb = sum(
                    min(0.0, float(row[c][0]))
                    for c in comp_cols[:ci]
                    if len(row)
                )
                pos_bottoms.append(pb)
                neg_bottoms.append(nb)
            v = [vals.get(day, 0.0) for day in all_days]
            axes[1].bar(
                [i + k * width for i in idx],
                v,
                width=width,
                bottom=[pb if x >= 0 else nb for x, pb, nb in
                        zip(v, pos_bottoms, neg_bottoms)],
                color=colour,
                alpha=0.85,
                label=col if k == 0 else None,
            )
    axes[0].set_ylabel("cum net")
    axes[0].legend(fontsize=7, ncol=3)
    axes[0].grid(alpha=0.3)
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axes[1].set_ylabel("daily net")
    axes[1].set_xticks([i + 0.4 for i in idx])
    axes[1].set_xticklabels([d.strftime("%m-%d") for d in all_days], rotation=45)
    axes[1].legend(fontsize=7, ncol=3)
    axes[1].grid(alpha=0.3)
    axes[2].set_ylabel("CNY")
    axes[2].set_xlabel("MSK")
    axes[2].legend(fontsize=7, ncol=3)
    axes[2].grid(alpha=0.3)
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    return fig


def plot_segment(run_dir, day=None, start=None, minutes: int = 30):
    """4-panel segment chart of a pair_twap run (fixed scales/markers).

    Panels: CNYRUBF mid + resting quotes + fills; CNYRUB_TOM same; basis
    vs fair/TWAP+/-edge; pair position + minute exposure. Auto-picks the
    30-min window with most maker fills unless day/start are given.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    d = Path(run_dir)
    t = _load_tables(d)
    fills = t["fills"].with_columns((pl.col("price") / SCALE).alias("px"))
    orders = t["orders"].with_columns((pl.col("price") / SCALE).alias("px"))
    pos = t["positions"].with_columns(
        pl.when(pl.col("mid") > 0).then(pl.col("mid")).alias("mid")
    )
    slog = t.get("strategy_log")
    import tomllib

    edge = tomllib.loads((d / "run.toml").read_text(encoding="utf-8"))["params"].get(
        "edge", 0.003
    )

    mf = fills.filter(pl.col("maker"))
    if day is None:
        day = (
            mf.group_by(mf["ts"].dt.date().alias("day"))
            .agg(pl.len())
            .sort("len", descending=True)["day"][0]
        )
    elif isinstance(day, str):
        day = dt.date.fromisoformat(day)
    day_fills = mf.filter(mf["ts"].dt.date() == day)
    if start is None:
        t0 = (
            day_fills.group_by(day_fills["ts"].dt.truncate("30m").alias("bin"))
            .agg(pl.len())
            .sort("len", descending=True)["bin"][0]
        )
    else:
        h, m = map(int, start.split(":"))
        t0 = dt.datetime.combine(day, dt.time(h, m), _MSK_TZ)
    t1 = t0 + dt.timedelta(minutes=minutes)

    def in_win(df):
        return df.filter((df["ts"] >= _msklit(t0)) & (df["ts"] < _msklit(t1)))

    tick = {"CNYRUBF": 0.001, "CNYRUB_TOM": 0.0005}
    # exact hedge/unwind order ids from the log; passive-hedge fills are
    # maker fills on hedge orders
    hedge_ids = _log_ids(slog, "hedge") | _log_ids(slog, "fill_hedge")
    unwind_ids = _log_ids(slog, "unwind")

    fig, axes = plt.subplots(
        4, 1, figsize=(16, 12), sharex=True, gridspec_kw={"hspace": 0.08}
    )
    for ax, sym in zip(axes[:2], ["CNYRUBF", "CNYRUB_TOM"]):
        p_ = in_win(
            pos.filter(pl.col("symbol") == sym, pl.col("mid").is_not_null())
        ).sort("ts")
        ax.plot(p_["ts"], p_["mid"], lw=0.7, color="grey", label="mid")
        if len(p_):
            pad = 8 * tick[sym]
            ax.set_ylim(p_["mid"].min() - pad, p_["mid"].max() + pad)
        o = (
            orders.filter((pl.col("symbol") == sym) & pl.col("px").is_not_null())
            .group_by("id")
            .agg(
                pl.col("ts").min().alias("a"),
                pl.col("ts").max().alias("b"),
                pl.col("px").first(),
                pl.col("side").first(),
            )
            .filter((pl.col("a") < _msklit(t1)) & (pl.col("b") > _msklit(t0)))
        )
        for r in o.iter_rows(named=True):
            c = "tab:blue" if r["side"] == "B" else "tab:red"
            ax.plot(
                [max(r["a"], t0), min(r["b"], t1)],
                [r["px"]] * 2,
                color=c,
                lw=0.6,
                alpha=0.6,
            )
        fm = in_win(fills.filter(pl.col("symbol") == sym, pl.col("maker")))
        ft = in_win(fills.filter(pl.col("symbol") == sym, ~pl.col("maker")))
        hedge_m = fm.filter(pl.col("order_id").is_in(list(hedge_ids)))
        quote_m = fm.filter(~pl.col("order_id").is_in(list(hedge_ids)))
        for side, mark, c, lab in [
            ("B", "^", "tab:blue", "maker buy"),
            ("S", "v", "tab:red", "maker sell"),
        ]:
            q = quote_m.filter(pl.col("side") == side)
            ax.scatter(q["ts"], q["px"], marker=mark, s=18, color=c, label=lab)
        ax.scatter(
            hedge_m["ts"], hedge_m["px"], marker="s", s=16,
            color="tab:orange", label="passive hedge",
        )
        uw = ft.filter(pl.col("order_id").is_in(list(unwind_ids)))
        rest = ft.filter(~pl.col("order_id").is_in(list(unwind_ids)))
        ax.scatter(rest["ts"], rest["px"], marker="x", s=14, color="k", label="taker")
        ax.scatter(
            uw["ts"], uw["px"], marker="X", s=16, color="tab:purple", label="unwind"
        )
        ax.set_ylabel(sym)
        ax.legend(loc="upper right", fontsize=7, ncol=5)
        ax.grid(alpha=0.3)
        ax.set_xlim(t0, t1)

    pf = in_win(
        pos.filter(pl.col("symbol") == "CNYRUBF", pl.col("mid").is_not_null())
    ).select("ts", "mid").sort("ts")
    pt = in_win(
        pos.filter(pl.col("symbol") == "CNYRUB_TOM", pl.col("mid").is_not_null())
    ).select("ts", "mid").sort("ts")
    b = pf.join_asof(pt, on="ts", suffix="_tom")
    axes[2].plot(
        b["ts"], b["mid"] - b["mid_tom"], lw=0.6, color="k", label="basis F-TOM"
    )
    if slog is not None:
        tw = slog.filter(
            pl.col("kind") == "minute",
            pl.col("key").is_in(["twap", "fair"]),
            (pl.col("ts") >= _msklit(t0 - dt.timedelta(minutes=5))),
            pl.col("ts") < _msklit(t1),
        ).sort("ts")
        band = None
        for key, color in [("twap", "tab:green"), ("fair", "tab:cyan")]:
            s = tw.filter(pl.col("key") == key)
            if len(s):
                axes[2].step(
                    s["ts"], s["value"], where="post", color=color, lw=1.0, label=key
                )
                band = s
        if band is not None:
            axes[2].step(
                band["ts"], band["value"] + edge, where="post", lw=0.6, ls="--",
                color="tab:green", label="band edge",
            )
            axes[2].step(
                band["ts"], band["value"] - edge, where="post", lw=0.6, ls="--",
                color="tab:green",
            )
    axes[2].set_ylabel("basis")
    axes[2].legend(loc="upper right", fontsize=7, ncol=3)
    axes[2].grid(alpha=0.3)
    axes[2].set_xlim(t0, t1)

    pos_f_w = in_win(
        t["positions"]
        .filter(pl.col("symbol") == "CNYRUBF")
        .select("ts", "position")
        .sort("ts")
    )
    axes[3].step(
        pos_f_w["ts"], pos_f_w["position"] * 1000, where="post",
        color="tab:purple", lw=0.9, label="pair pos (F lots x1000)",
    )
    if slog is not None:
        ex = slog.filter(
            pl.col("kind") == "minute",
            pl.col("key") == "exposure",
            (pl.col("ts") >= _msklit(t0 - dt.timedelta(minutes=5))),
            pl.col("ts") < _msklit(t1),
        ).sort("ts")
        axes[3].step(
            ex["ts"], ex["value"], where="post", color="tab:orange",
            lw=0.9, label="exposure (minute)",
        )
    axes[3].set_ylabel("CNY")
    axes[3].legend(loc="upper right", fontsize=7)
    axes[3].grid(alpha=0.3)
    axes[3].set_xlim(t0, t1)
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=_MSK_TZ))
    axes[3].set_xlabel("MSK")
    fig.suptitle(f"{d.name}  {day}  {t0:%H:%M}-{t1:%H:%M} MSK", y=0.995)
    return fig


def plot_fair(run_dir, day=None):
    """One day of the fair-value machinery: basis vs TWAP, prior, blend.

    Shows the 1s basis, the intraday TWAP, the prior (funding-field value
    from lag_days back), the blended fair the strategy actually quotes
    around, fair +/- edge, and our maker fills on the basis axis.
    """
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import tomllib

    d = Path(run_dir)
    t = _load_tables(d)
    fills = t["fills"].with_columns((pl.col("price") / SCALE).alias("px"))
    pos = t["positions"].with_columns(
        pl.when(pl.col("mid") > 0).then(pl.col("mid")).alias("mid")
    )
    slog = t["strategy_log"]
    params = tomllib.loads((d / "run.toml").read_text(encoding="utf-8"))["params"]
    edge = params.get("edge", 0.003)

    mf = fills.filter(pl.col("maker"))
    if day is None:
        day = (
            mf.group_by(mf["ts"].dt.date().alias("day"))
            .agg(pl.len())
            .sort("len", descending=True)["day"][0]
        )
    elif isinstance(day, str):
        day = dt.date.fromisoformat(day)
    # window: twap_start - 5 min .. trade_end + 10 min (the pre-open / late
    # FORTS tail mid marks squash the axis otherwise)
    def _hms(key, default):
        h, m, s = map(int, params.get(key, default).split(":"))
        return dt.timedelta(hours=h, minutes=m, seconds=s)

    t0 = (
        dt.datetime.combine(day, dt.time(0, 0), _MSK_TZ)
        + _hms("twap_start", "10:00:00")
        - dt.timedelta(minutes=5)
    )
    t1 = (
        dt.datetime.combine(day, dt.time(0, 0), _MSK_TZ)
        + _hms("trade_end", "18:45:00")
        + dt.timedelta(minutes=10)
    )

    pf = (
        pos.filter(
            pl.col("symbol") == "CNYRUBF",
            pl.col("mid").is_not_null(),
            (pl.col("ts") >= _msklit(t0)) & (pl.col("ts") < _msklit(t1)),
        )
        .select("ts", "mid")
        .sort("ts")
    )
    pt = (
        pos.filter(
            pl.col("symbol") == "CNYRUB_TOM",
            pl.col("mid").is_not_null(),
            (pl.col("ts") >= _msklit(t0)) & (pl.col("ts") < _msklit(t1)),
        )
        .select("ts", "mid")
        .sort("ts")
    )
    b = pf.join_asof(pt, on="ts", suffix="_tom")

    fig, ax = plt.subplots(figsize=(15, 6))
    ax.plot(
        b["ts"], b["mid"] - b["mid_tom"], lw=0.5, color="grey", label="basis F-TOM"
    )
    prior_rows = slog.filter(
        pl.col("kind") == "prior", pl.col("ts").dt.date() == day
    )
    prior_val = (
        prior_rows["value"][0]
        if len(prior_rows) and prior_rows["value"][0] != 0
        else None
    )
    prior_txt = prior_rows["text"][0] if len(prior_rows) else ""
    for key, color, lab in [
        ("twap", "tab:green", "twap"),
        ("fair", "tab:cyan", "fair (blend)"),
    ]:
        s = slog.filter(
            pl.col("kind") == "minute",
            pl.col("key") == key,
            pl.col("ts").dt.date() == day,
        ).sort("ts")
        if len(s):
            ax.step(s["ts"], s["value"], where="post", color=color, lw=1.0, label=lab)
            ax.step(s["ts"], s["value"] + edge, where="post", color=color, lw=0.5, ls="--")
            ax.step(s["ts"], s["value"] - edge, where="post", color=color, lw=0.5, ls="--")
    if prior_val is not None:
        ax.axhline(
            prior_val, color="tab:red", lw=0.9, ls=":", label=f"prior ({prior_txt})"
        )
        pw = slog.filter(
            pl.col("kind") == "minute",
            pl.col("key") == "prior_w",
            pl.col("ts").dt.date() == day,
        ).sort("ts")
        if len(pw):
            ax2 = ax.twinx()
            ax2.step(
                pw["ts"], pw["value"], where="post", color="tab:red",
                lw=0.7, ls="-.", alpha=0.6, label="prior_w",
            )
            ax2.set_ylim(-0.05, 1.05)
            ax2.set_ylabel("prior_w", color="tab:red")
            ax2.tick_params(axis="y", labelcolor="tab:red")
            ax2.legend(fontsize=7, loc="lower right")
    # our maker fills projected on the basis axis at their timestamps
    fm = mf.filter(pl.col("ts").dt.date() == day)
    fb = fm.join_asof(
        b.with_columns((pl.col("mid") - pl.col("mid_tom")).alias("basis")).select(
            "ts", "basis"
        ),
        on="ts",
    )
    for sym, mark, c in [
        ("CNYRUBF", "^", "tab:blue"),
        ("CNYRUB_TOM", "o", "tab:orange"),
    ]:
        q = fb.filter(pl.col("symbol") == sym)
        ax.scatter(q["ts"], q["basis"], marker=mark, s=14, color=c, label=f"fill {sym}")
    ax.set_ylabel("basis F-TOM")
    ax.set_xlabel("MSK")
    ax.set_title(f"{d.name}  {day}")
    ax.legend(fontsize=7, ncol=4)
    ax.grid(alpha=0.3)
    ax.set_xlim(t0, t1)
    basis_win = (b["mid"] - b["mid_tom"]).drop_nulls()
    if len(basis_win):
        lo, hi = float(basis_win.min()), float(basis_win.max())
        pad = max((hi - lo) * 0.15, edge * 1.5)
        ax.set_ylim(lo - pad, hi + pad)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=_MSK_TZ))
    return fig
