"""Two-sided sweep traps with a passive exit, on the event-driven L3 simulator.

The trading logic lives in Rust (``crates/qr-sim/src/trap.rs``, strategy
``trap_unload``). This module prepares one run per symbol-day, caches what is
needed from it and turns fills into positions ("episodes") and statistics.

Only ``raw_events`` are read: neither features nor the rub_flow universe are
needed. The symbols of a day are cut out of the day partition into a small
temporary store once and every variant replays that.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .. import sim
from ..mm import sample
from . import rub_flow as rf
from . import rub_stats as st

SEC = 1_000_000_000
MSK = timezone(timedelta(hours=3))
LAST_TRADE = {"CNY000000TOD": "17:45"}     # TOD stops before the fx session ends
SKIP_SESSIONS = ("auction", "clearing", "negotiated")
MAX_CROSSED = 0.001                         # same limit as checks.quick_check


def msk_ns(day: str, hhmm: str) -> int:
    return int(datetime.fromisoformat(f"{day}T{hhmm}").replace(tzinfo=MSK).timestamp()) * SEC


def trading_blocks(calendar, market: str, day: str, last: str | None = None,
                   back: int = 5, max_gap_s: float = 600.0) -> list[list[int]]:
    """[start, end] ns of uninterrupted trading around partition ``day``.

    Sessions closer than ``max_gap_s`` are one block (the 14:00 clearing does
    not end it, the evening clearing and the night do). Earlier days are kept
    because a futures partition may start on the previous evening."""
    days = sample._calendar_days(str(calendar))
    out: list[list[int]] = []
    for k in range(back, -1, -1):
        d = (date.fromisoformat(day) - timedelta(days=k)).isoformat()
        sec = days.get(d, {}).get("sections", {}).get(market, {})
        for s in sorted(sec.get("sessions") or [], key=lambda x: x["start"]) if sec.get("trading") else []:
            if any(x in s["session"] for x in SKIP_SESSIONS):
                continue
            a, b = msk_ns(d, s["start"]), msk_ns(d, s["end"])
            if last:
                b = min(b, msk_ns(d, last))
            if b <= a:
                continue
            if out and a - out[-1][1] <= max_gap_s * SEC:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
    return out


def make_config(cfg, market: str, inst: str, symbol: str, day: str, store, out, params: dict,
                latency_ms: float = 10.0) -> dict:
    u = cfg.units()[inst]
    lot = u["qty_base"] / u["price_div"]
    if lot != int(lot):
        raise ValueError(f"{inst}: fractional lot multiplier {lot}")
    lat = int(latency_ms * 1e6)
    return {
        "store": str(store), "out": str(out), "market": market, "start": day, "end": day,
        "symbols": [symbol], "strategy": "trap_unload", "calendar": str(cfg.calendar),
        "section_map": str(cfg.section_map), "order_latency_ns": lat, "cancel_latency_ns": lat,
        "max_position": 10**12, "max_order_qty": 10**12, "lot_sizes": {symbol: int(lot)},
        "symbol_fees": {symbol: {"maker_bps": u["maker"] * 1e4, "taker_bps": u["taker"] * 1e4}},
        "flatten": "none", "through_fill": "volume", "bar": "10s",
        "params": {"tick_size": cfg.mcfg(market, [symbol]).tick_scaled(symbol),
                   "qty_step": 1000 if market == "fx" else 1,
                   "blocks": trading_blocks(cfg.calendar, market, day, LAST_TRADE.get(inst))} | params,
    }


def _slim_store(cfg, market: str, day: str, symbols: list[str], root: Path) -> dict[str, tuple[int, int]]:
    """Copy the symbols of one day partition to ``root/<symbol>/raw_events/...``;
    returns the first and last ts of each. One pass over the big day file."""
    part = Path("raw_events") / f"market={market}" / f"date={day}"
    t = ds.dataset(sorted((Path(cfg.store) / part).glob("part-*.parquet")), format="parquet").to_table(
        filter=ds.field("symbol").isin(symbols))
    span = {}
    for s in symbols:
        x = t.filter(ds.field("symbol") == s)
        (root / s / part).mkdir(parents=True)
        pq.write_table(x, root / s / part / "part-0.parquet", compression="zstd")
        ts = x["ts_ns"].cast("int64")
        span[s] = int(ts[0].as_py()), int(ts[len(ts) - 1].as_py())
    return span


def _extract(run_dir: Path) -> dict[str, pl.DataFrame]:
    r = sim.load_run(run_dir, raw_int=True)
    log = r.strategy_log
    roles = log.filter(pl.col("kind") == "order").select(
        pl.col("value").cast(pl.UInt64).alias("order_id"), pl.col("key").alias("role"))
    fills = r.fills.join(roles, on="order_id", how="left", maintain_order="left").select(
        "order_id", "ts_ns", "role", "side", (pl.col("price") / 1e8).alias("price"), "qty", "maker",
        "trade_through", "notional", "fee", "trade_id")
    dist = log.filter(pl.col("kind") == "trap_fill")["value"]
    if len(dist) != (fills["role"] == "trap").sum():
        raise RuntimeError(f"{run_dir}: trap fills and log rows differ")
    k = np.flatnonzero((fills["role"] == "trap").to_numpy())
    d = np.full(fills.height, np.nan)
    d[k] = dist.to_numpy()
    tx = (log.filter(pl.col("kind").is_in(["new", "move", "cancel"]))
          .select(pl.col("text").cast(pl.Int64).alias("second"), "kind", pl.col("key").alias("role"),
                  pl.col("value").cast(pl.Int64).alias("n")))
    pos = r.positions.select("ts_ns", "position", "mid", "pnl_net")
    info = log.filter(pl.col("kind").is_in(["size", "book"])).select("key", "value")
    lv = log.filter(pl.col("kind") == "lv")
    if lv.height:
        lv = lv.pivot(on="key", index="ts_ns", values="value", aggregate_function="last").sort("ts_ns")
        lv = lv.select(
            "ts_ns",
            *[(pl.col(c) if c in lv.columns else pl.lit(None, dtype=pl.Float64).alias(c)) / 1e8
              for c in ("bid", "ask", "trap_buy", "trap_sell", "exit", "deep_buy", "deep_sell")])
    else:
        lv = pl.DataFrame(schema={"ts_ns": pl.Int64, "bid": pl.Float64, "ask": pl.Float64,
                                  "trap_buy": pl.Float64, "trap_sell": pl.Float64, "exit": pl.Float64,
                                  "deep_buy": pl.Float64, "deep_sell": pl.Float64})
    return {"fills": fills.with_columns(pl.Series("depth_bp", d)), "tx": tx, "pos": pos,
            "info": info, "lv": lv}


def run_market_day(cfg, rows: list[dict], variants: dict, out: Path, key: str) -> None:
    """All variants of every symbol of one (market, day); finished ones stay cached."""
    market, day = rows[0]["market"], rows[0]["day"]
    todo = [(r, v) for r in rows for v in variants
            if not (out / key / f"{r['instrument']}_{day}" / v / "done.json").exists()]
    if not todo:
        return
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="slim-", dir=out, ignore_cleanup_errors=True) as tmp:
        tmp = Path(tmp)
        span = _slim_store(cfg, market, day, sorted({r["symbol"] for r, _ in todo}), tmp)
        for r, name in todo:
            inst, symbol = r["instrument"], r["symbol"]
            p = dict(variants[name])
            lat = p.pop("latency_ms", 10.0)
            params = {k: (x[inst] if isinstance(x, dict) else x) for k, x in p.items()}
            c = make_config(cfg, market, inst, symbol, day, tmp / symbol, tmp / "sim", params, lat)
            run_dir = sim.run(c, qr_binary=cfg.qr_bin)
            first, last = span[symbol]
            quoted = sum(max(0, min(b, last) - max(a, first)) for a, b in c["params"]["blocks"]) / SEC
            dst = out / key / f"{inst}_{day}" / name
            dst.mkdir(parents=True, exist_ok=True)
            for k, t in _extract(run_dir).items():
                t.write_parquet(dst / f"{k}.parquet")
            (dst / "done.json").write_text(json.dumps(
                {"symbol": symbol, "seconds": quoted, "lot": c["lot_sizes"][symbol]}))
            shutil.rmtree(run_dir, ignore_errors=True)


def resolve_days(cfg, instruments: list[str]) -> pl.DataFrame:
    """[day, market, instrument, symbol] of the front contracts, raw data only."""
    inst = [i for i in cfg.instruments if i.name in instruments]
    # one pass per day file fills the symbol index for all families at once
    for market in sorted({i.market for i in inst}):
        names = [i.name for i in inst if i.market == market]
        for d in rf.days(cfg):
            sample.day_index(cfg.mcfg(market), d, names=names)
    rows = [{"day": d, "market": i.market, "instrument": i.name, "symbol": rf.front_symbol(cfg, d, i)}
            for d in rf.days(cfg) for i in inst]
    return pl.DataFrame(rows).filter(pl.col("symbol").is_not_null())


def run_all(cfg, days: pl.DataFrame, variants: dict, out: Path, workers: int = 4, log=print) -> Path:
    exe = hashlib.sha256(Path(cfg.qr_bin).read_bytes()).hexdigest()
    key = hashlib.sha256(json.dumps([exe, cfg.units(), LAST_TRADE], sort_keys=True).encode()).hexdigest()[:10]
    # a variant is cached under its name + parameters, so editing one reruns only it
    named = {f"{v}-{hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:8]}": p
             for v, p in variants.items()}
    tasks, t0 = [g.to_dicts() for g in days.partition_by("day", "market")], datetime.now()
    with ThreadPoolExecutor(workers) as ex:
        fut = [ex.submit(run_market_day, cfg, g, named, out, key) for g in tasks]
        for n, f in enumerate(as_completed(fut), 1):
            f.result()
            if n % 10 == 0 or n == len(fut):
                log(f"{n}/{len(fut)} market-days, {(datetime.now() - t0).total_seconds():.0f} s", flush=True)
    return out / key


def load_table(root: Path, days: pl.DataFrame, variants: dict, name: str) -> pl.DataFrame:
    """Concatenated ``fills`` / ``tx`` / ``pos`` / ``info`` of every run."""
    out = []
    for v, p in variants.items():
        h = f"{v}-{hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()[:8]}"
        for r in days.iter_rows(named=True):
            d = root / f"{r['instrument']}_{r['day']}" / h
            t = pl.read_parquet(d / f"{name}.parquet") if name != "done" else pl.DataFrame(
                [json.loads((d / "done.json").read_text())])
            out.append(t.with_columns(pl.lit(v).alias("variant"), pl.lit(r["instrument"]).alias("instrument"),
                                      pl.lit(r["day"]).alias("date")))
    t = pl.concat(out, how="diagonal_relaxed")
    if name == "lv":  # older caches predate some lv columns
        t = t.with_columns([pl.lit(None, dtype=pl.Float64).alias(c)
                            for c in ("deep_buy", "deep_sell") if c not in t.columns])
    return t


# ------------------------------------------------------------------ episodes


def episodes(fills: pl.DataFrame, lot: float = 1.0) -> pl.DataFrame:
    """Positions of ONE run: from flat to flat. A fill that flips the sign
    closes one episode and opens the next with the rest of its quantity.

    ``open_rub`` / ``open_px`` describe everything that increased the position,
    ``net_rub`` = cash earned after fees. ``t_close`` runs from the first fill
    to flat, ``t_half`` / ``t_90`` to the moment 50% / 90% of all that was
    opened is closed. Shares of the closed volume: ``by_unload`` (passive),
    ``by_taker`` (an exit order that crossed), ``by_trap`` (the opposite trap),
    ``by_force`` (end of the block)."""
    rows, cur, pos = [], None, 0
    for r in fills.iter_rows(named=True):
        q = r["qty"] * (1 if r["side"] == "B" else -1)
        fee_unit = r["fee"] / r["qty"]
        while q:
            if cur is None:
                cur = {"start": r["ts_ns"], "side": 1 if q > 0 else -1, "peak": 0, "opened": 0, "open_cash": 0.0,
                       "cash": 0.0, "fee": 0.0, "fills": 0, "entries": set(), "closes": [],
                       "depth": 0.0, "share": dict.fromkeys(("unload", "taker", "trap", "force"), 0)}
            grow = q * cur["side"] > 0
            n = abs(q) if grow else min(abs(q), abs(pos))
            step = n * (1 if q > 0 else -1)
            pos += step
            q -= step
            cash = -step * r["price"] * lot
            cur["cash"] += cash
            cur["fee"] += fee_unit * n
            cur["fills"] += 1
            if grow:
                cur["opened"] += n
                cur["open_cash"] += abs(cash)
                cur["depth"] += n * (r["depth_bp"] if r["depth_bp"] == r["depth_bp"] else 0.0)
                cur["entries"].add(r["ts_ns"])
                cur["peak"] = max(cur["peak"], abs(pos))
            else:
                how = ("trap" if r["role"] == "trap" else "force" if r["role"] == "close"
                       else "unload" if r["maker"] else "taker")
                cur["share"][how] += n
                cur["closes"].append((r["ts_ns"], n))
            if pos == 0:
                t = np.array([c[0] for c in cur["closes"]])
                done = np.cumsum([c[1] for c in cur["closes"]]) / cur["opened"]
                at = lambda x: float(t[np.searchsorted(done, x - 1e-9)] - cur["start"]) / SEC
                o = cur["opened"]
                net = cur["cash"] - cur["fee"]
                rows.append({"start": cur["start"], "end": r["ts_ns"], "side": cur["side"], "opened": o,
                             "peak": cur["peak"], "open_px": cur["open_cash"] / o / lot, "open_rub": cur["open_cash"],
                             "peak_rub": cur["peak"] * cur["open_cash"] / o, "depth_bp": cur["depth"] / o,
                             "entries": len(cur["entries"]), "fills": cur["fills"], "fee_rub": cur["fee"],
                             "net_rub": net, "net_bp": net / cur["open_cash"] * 1e4,
                             "t_close": (r["ts_ns"] - cur["start"]) / SEC, "t_half": at(0.5), "t_90": at(0.9)}
                            | {f"by_{k}": v / o for k, v in cur["share"].items()})
                cur = None
    if pos:
        raise RuntimeError(f"position {pos} left at the end of the run")
    return pl.DataFrame(rows)


def add_excursion(ep: pl.DataFrame, pos: pl.DataFrame) -> pl.DataFrame:
    """``mae_rub``: worst marked PnL during the episode, 10 s snapshots."""
    t, v = pos["ts_ns"].to_numpy(), pos["pnl_net"].to_numpy()
    base = ep["net_rub"].cum_sum().shift(1).fill_null(0.0).to_numpy()
    out = []
    for a, b, p, net in zip(ep["start"], ep["end"], base, ep["net_rub"]):
        i, j = np.searchsorted(t, [a, b], "right")
        out.append(min(0.0, net, float(v[i:j].min() - p) if j > i else 0.0))
    return ep.with_columns(pl.Series("mae_rub", out))


def build_episodes(root: Path, days: pl.DataFrame, variants: dict) -> pl.DataFrame:
    F, P, D = (load_table(root, days, variants, n) for n in ("fills", "pos", "done"))
    key = ["variant", "instrument", "date"]
    P = {k: g for k, g in P.partition_by(key, as_dict=True).items()}
    lots = {(r["variant"], r["instrument"], r["date"]): r["lot"] for r in D.iter_rows(named=True)}
    out = []
    for k, g in F.partition_by(key, as_dict=True, maintain_order=True).items():
        e = add_excursion(episodes(g, lots[k]), P[k])
        # the simulator's own ledger must agree with the fills
        if abs(e["net_rub"].sum() - P[k]["pnl_net"][-1]) > 1.0:
            raise RuntimeError(f"{k}: episodes {e['net_rub'].sum():.2f} != ledger {P[k]['pnl_net'][-1]:.2f}")
        out.append(e.with_columns(*[pl.lit(v).alias(n) for n, v in zip(key, k)]))
    return pl.concat(out, how="vertical_relaxed").sort(*key[:2], "start")


# ---------------------------------------------------------------- statistics


def crossed_days(info: pl.DataFrame) -> pl.DataFrame:
    """Share of crossed books per symbol-day; ``bad`` days break the fills."""
    w = info.filter(pl.col("key").is_in(["packets", "crossed"])).pivot(
        on="key", index=["instrument", "date"], values="value", aggregate_function="first")
    return w.with_columns((pl.col("crossed") / pl.col("packets")).alias("share")).with_columns(
        (pl.col("share").fill_nan(1.0) > MAX_CROSSED).alias("bad"))


def daily(ep: pl.DataFrame, days: list[str]) -> np.ndarray:
    d = dict(ep.group_by("date").agg(pl.col("net_rub").sum()).iter_rows())
    return np.array([d.get(x, 0.0) for x in days])


def pnl_stats(ep: pl.DataFrame, days: list[str], n_boot: int = 4000, seed: int = 7) -> dict:
    """PnL per day in thousand RUB (days without trades = 0) and per RUB traded."""
    y, day = ep["net_rub"].to_numpy(), daily(ep, days) / 1e3
    z = st.mean_t(y, st.clusters(ep["start"].to_numpy()))
    b = np.random.default_rng(seed).choice(day, (n_boot, len(day))).mean(1)
    eq = np.r_[0.0, np.cumsum(day)]
    up = day[day > 0].sum()
    return {"days": len(days), "positions": len(y), "krub_day": float(day.mean()),
            "lo": float(np.quantile(b, 0.05)), "hi": float(np.quantile(b, 0.95)), "t": z["t"],
            "p": st.one_sided_p(z["t"], 1), "wbp": float(y.sum() / ep["open_rub"].sum() * 1e4),
            "hit": float((y > 0).mean()), "pos_days": float((day > 0).mean()), "worst_day": float(day.min()),
            "worst_pos": float(y.min() / 1e3), "worst_mae": float(ep["mae_rub"].min() / 1e3),
            "dd": float((np.maximum.accumulate(eq) - eq).max()),
            "top_day": float(day.max() / up) if up > 0 else np.nan}


def exit_stats(ep: pl.DataFrame) -> dict:
    """How fast and by whom positions are closed; shares weighted by volume."""
    w = ep["open_rub"].to_numpy()
    q = lambda c, p: float(np.quantile(ep[c].to_numpy(), p))
    share = {k: float((ep[k].to_numpy() * w).sum() / w.sum()) for k in ("by_unload", "by_taker", "by_trap", "by_force")}
    minutes = ep["t_close"].to_numpy() / 60
    return {"positions": ep.height, "open_mrub": float(w.mean() / 1e6), "open_p90": q("open_rub", 0.9) / 1e6,
            "close_mean_min": float(minutes.mean()), "close_med_min": q("t_close", 0.5) / 60,
            "close_p90_min": q("t_close", 0.9) / 60, "close_max_min": float(minutes.max()),
            "half_med_min": q("t_half", 0.5) / 60,
            "mrub_per_min": float(w.sum() / 1e6 / max(minutes.sum(), 1e-9))} | share


def tx_stats(tx: pl.DataFrame, seconds: float, ep: pl.DataFrame) -> dict:
    """Order traffic: per second of quoting; seconds without orders count as 0."""
    s = tx.group_by("date", "second").agg(pl.col("n").sum())["n"].to_numpy()
    full = np.r_[s, np.zeros(max(0, int(seconds) - len(s)))]
    n = lambda role, kind: int(tx.filter((pl.col("role") == role) & (pl.col("kind") == kind))["n"].sum())
    hold = float(ep["t_close"].sum()) if ep.height else np.nan
    return {"moves_trap_s": n("trap", "move") / seconds, "moves_exit_s": n("unload", "move") / hold,
            "tx_s": float(full.mean()), "tx_p99": float(np.quantile(full, 0.99)), "tx_max": int(full.max()),
            "sec_over_30": float((full > 30).mean()), "tx_day": float(full.sum() / tx["date"].n_unique())}
