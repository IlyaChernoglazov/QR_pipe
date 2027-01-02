"""rub_flow P0: universe + aggressor event table.

Thin orchestration shell — all heavy compute lives in Rust (`qr alpha events`).
Notebook 00 calls :func:`build_universe` (the ONLY place checks run); every
later notebook calls :func:`load_universe` / :func:`load_events` and never
recomputes checks.

Layout under ``cfg.out_root`` (``QR_ALPHA_OUT``, default
``{root}/store/research/alpha/rub_flow``)::

    universe/{key}/symbol_days.parquet + manifest.json
    events/market=M/date=D/part-0.parquet          (qr alpha events)
    events_summary/market=M/date=D/part-0.parquet
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from ..mm import checks, data, sample
from ..mm.config import MMConfig, _env, _env_list
from ..mm.s2 import ts_resolution

DEFAULT_INSTRUMENTS = (
    "fx:CNYRUB_TOM,fx:CNY000000TOD,futures:CNYRUBF,futures:CR,futures:Si,futures:USDRUBF"
)
DEFAULT_TOML = Path(__file__).resolve().parents[4] / "config" / "alpha" / "rub_flow.toml"
USDCNY_BAND = (4.0, 12.0)  # plausible implied USD/CNY = USDRUBF/CNYRUB_TOM
PRICE_TOL = 0.03


@dataclass
class RubFlowConfig(MMConfig):
    """MMConfig (root/store/calendar/qr_bin) + rub_flow specifics."""

    instruments_text: str = field(
        default_factory=lambda: _env("QR_ALPHA_INSTRUMENTS") or DEFAULT_INSTRUMENTS
    )
    split_text: str = field(default_factory=lambda: _env("QR_ALPHA_SPLIT") or "0.5,0.25,0.25")

    def __post_init__(self):
        super().__post_init__()
        self.instruments = sample.parse_instruments(self.instruments_text)
        parts = [float(x) for x in self.split_text.split(",")]
        if len(parts) != 3 or any(p < 0 for p in parts):
            raise ValueError(f"QR_ALPHA_SPLIT must be 'dev,val,test', got {self.split_text!r}")
        self.split = tuple(parts)
        if _env("QR_ALPHA_MIN_TRADES"):
            self.min_trades = int(_env("QR_ALPHA_MIN_TRADES"))

    @property
    def out_root(self) -> Path:
        return Path(
            _env("QR_ALPHA_OUT") or self.root / "store" / "research" / "alpha" / "rub_flow"
        )

    @property
    def vol_frozen(self) -> Path:
        return Path(_env("QR_VOL_FROZEN") or self.store / "research" / "vol" / "frozen" / "v1")

    @property
    def toml_path(self) -> Path:
        return Path(_env("QR_ALPHA_TOML") or DEFAULT_TOML)

    def units(self) -> dict:
        """Per-instrument unit conversion table from config/alpha/rub_flow.toml."""
        import tomllib

        return tomllib.loads(self.toml_path.read_text(encoding="utf-8"))

    def mcfg(self, market: str, symbols=()) -> MMConfig:
        """Per-market MMConfig view (quick_check / day_index / data helpers)."""
        cfg = MMConfig(root=self.root, market=market, symbols=tuple(symbols))
        cfg.start, cfg.end, cfg.dates = self.start, self.end, self.dates
        cfg.min_trades = self.min_trades
        cfg.spec_file, cfg.profile_file = self.spec_file, self.profile_file
        cfg.__post_init__()  # re-apply env (dates); market/symbols stay explicit
        cfg.market, cfg.symbols = market, tuple(symbols)
        return cfg


# --------------------------------------------------------------------- days


def days(cfg: RubFlowConfig) -> list[str]:
    """Requested days present on ALL instrument markets (explicit dates win)."""
    if cfg.dates:
        return sorted(cfg.dates)
    markets = sorted({i.market for i in cfg.instruments})
    sets = [set(data.trading_days(cfg.mcfg(m))) for m in markets]
    common = set.intersection(*sets) if sets else set()
    out = sorted(common)
    if cfg.start:
        out = [d for d in out if d >= cfg.start]
    if cfg.end:
        out = [d for d in out if d <= cfg.end]
    return out


def universe_key(cfg: RubFlowConfig, day_list: list[str]) -> str:
    """Short sha of (instruments, days, min_trades, vol dir) — universe id."""
    payload = {
        "instruments": [f"{i.market}:{i.name}" for i in cfg.instruments],
        "days": sorted(day_list),
        "min_trades": cfg.min_trades,
        "vol_frozen": str(cfg.vol_frozen),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def front_symbol(cfg: RubFlowConfig, day: str, inst) -> str | None:
    """Most-traded symbol matching ``inst`` (exact or family) on ``day``."""
    idx = sample.day_index(cfg.mcfg(inst.market), day, names=[inst.name])
    idx = idx.filter(
        pl.col("msk_date") == day
    ).filter(
        pl.col("symbol").map_elements(
            lambda s: sample.matches(inst.name, s), return_dtype=pl.Boolean
        )
    )
    if idx.height == 0:
        return None
    return idx.sort("n_trades", descending=True)["symbol"][0]


def split_days(day_list: list[str], split=(0.5, 0.25, 0.25)) -> dict[str, list[str]]:
    """Date-order split: n_test=round(n*f_test) tail, n_val=round(n*f_val), dev rest."""
    n = len(day_list)
    n_test = round(n * split[2])
    n_val = round(n * split[1])
    days_s = sorted(day_list)
    return {
        "dev": days_s[: n - n_test - n_val],
        "val": days_s[n - n_test - n_val : n - n_test],
        "test": days_s[n - n_test :],
    }


def _vol_days(cfg: RubFlowConfig, vol_inst: str) -> set[str]:
    fp = cfg.vol_frozen / f"{vol_inst}.parquet"
    if not fp.exists():
        return set()
    return set(
        pl.scan_parquet(fp).select("day").unique().collect()["day"].to_list()
    )


# ------------------------------------------------------------- build_universe


def build_universe(cfg: RubFlowConfig, force: bool = False, book_only: bool = False) -> dict:
    """Run all checks and write universe/{key}/symbol_days.parquet + manifest.

    This is the ONLY function that touches raw data quality; returns the
    check tables for display. ``common_days`` = days where every instrument
    passes quick_check on its resolved symbol.

    ``book_only=True`` — lightweight mode: checks ONLY book validity from
    ``top_of_book`` (no features/labels/frozen-vol), plus ts_grid and fees.
    Used when the raw range is wider than the built features/labels. The
    resulting ``symbol_days`` keeps the same schema (pass/n_trades/split) so
    downstream notebooks 01-08 still load it.
    """
    day_list = days(cfg)
    key = universe_key(cfg, day_list)
    out_dir = cfg.out_root / "universe" / key
    if not force and (out_dir / "symbol_days.parquet").exists():
        return load_universe(cfg, with_checks=True)

    # 1) resolve instrument -> concrete symbol per day (family front contract)
    roll = {}  # (inst.key, day) -> symbol | None
    by_market: dict[str, set[str]] = {}
    for inst in cfg.instruments:
        for d in day_list:
            sym = front_symbol(cfg, d, inst)
            roll[(inst.key, d)] = sym
            if sym:
                by_market.setdefault(inst.market, set()).add(sym)

    # 2) per-symbol-day quality (features path or lightweight book-only path)
    quality = {}
    for market, syms in by_market.items():
        mcfg = cfg.mcfg(market, sorted(syms))
        if book_only:
            quality[market] = checks.quick_book_check(mcfg, day_list)
        else:
            quality[market] = checks.quick_check(mcfg, day_list)

    # 3) per-day frozen-vol coverage (per instrument's vol_inst); book_only skips it
    vol_days = ({} if book_only else
                {i.key: _vol_days(cfg, cfg.units()[i.name]["vol_inst"])
                 for i in cfg.instruments})

    # 4) assemble symbol_days
    rows = []
    for inst in cfg.instruments:
        u = cfg.units()[inst.name]
        for d in day_list:
            sym = roll[(inst.key, d)]
            ok, reason, n_trades = False, "no symbol", 0
            if sym:
                q = quality[inst.market].filter(
                    (pl.col("date") == d) & (pl.col("symbol") == sym)
                )
                idx = sample.day_index(cfg.mcfg(inst.market), d, names=[inst.name])
                idx = idx.filter(
                    (pl.col("msk_date") == d) & (pl.col("symbol") == sym)
                )
                n_trades = int(idx["n_trades"].sum()) if idx.height else 0
                if q.height:
                    ok = bool(q["pass"][0])
                    reason = q["reason"][0] or ""
                else:
                    reason = "not checked"
            rows.append({
                "day": d, "market": inst.market, "instrument": inst.key,
                "symbol": sym, "pass": ok, "reason": reason,
                "n_trades": n_trades,
                "vol_coverage": (float(d in vol_days[inst.key]) if sym
                                 and inst.key in vol_days else 0.0),
            })
    symbol_days = pl.DataFrame(rows).sort("day", "instrument")

    common = [
        d for d in day_list
        if symbol_days.filter(pl.col("day") == d)["pass"].all()
    ]
    splits = split_days(common, cfg.split)
    split_of = {d: s for s, ds in splits.items() for d in ds}
    symbol_days = symbol_days.with_columns(
        pl.col("day").replace_strict(split_of, default=None).alias("split")
    )

    # 5) check tables (displayed by 00, verdicts stored in the manifest)
    if book_only:
        book_parts = []
        for m, q in quality.items():
            if not q.height:
                continue
            book_parts.append(q.with_columns(
                pl.lit(m).alias("market"),
                pl.when(pl.col("pass")).then(pl.lit("PASS"))
                .otherwise(pl.lit("FAIL")).alias("verdict"),
            ))
        checks_out = {
            "book": (pl.concat(book_parts, how="diagonal_relaxed")
                     if book_parts else pl.DataFrame(
                         schema={"market": pl.String, "symbol": pl.String,
                                 "verdict": pl.String})),
            "ts_grid": check_ts_grid(cfg, symbol_days),
            "fees": check_fees(cfg),
        }
    else:
        checks_out = {
            "aggressor": check_aggressor(cfg, symbol_days),
            "ts_grid": check_ts_grid(cfg, symbol_days),
            "vol_coverage": check_vol_coverage(cfg, symbol_days),
            "price_scale": check_price_scale(cfg, symbol_days),
            "fees": check_fees(cfg),
        }
    verdicts = [
        {"check": name, "verdict": _table_verdict(df)}
        for name, df in checks_out.items()
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    symbol_days.write_parquet(out_dir / "symbol_days.parquet")
    meta = _vol_metadata(cfg)
    manifest = {
        "key": key,
        "instruments": [f"{i.market}:{i.name}" for i in cfg.instruments],
        "days": day_list,
        "common_days": common,
        "split": splits,
        "min_trades": cfg.min_trades,
        "vol_frozen": str(cfg.vol_frozen),
        "vol_version": meta.get("version"),
        "book_only": book_only,
        "qr_bin": str(cfg.qr_bin),
        "qr_bin_mtime": cfg.qr_bin.stat().st_mtime if cfg.qr_bin.exists() else None,
        "git_sha": _git_sha(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checks": verdicts,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "key": key,
        "dir": out_dir,
        "symbol_days": symbol_days,
        "manifest": manifest,
        "checks": checks_out,
    }


def load_universe(cfg: RubFlowConfig, with_checks: bool = False):
    """Read the saved universe. Never computes — run 00 with the same env."""
    key = universe_key(cfg, days(cfg))
    p = cfg.out_root / "universe" / key / "symbol_days.parquet"
    if not p.exists():
        raise FileNotFoundError(
            f"rub_flow universe not found: {p}\n"
            f"Run 00_data_check with the same env "
            f"(QR_ALPHA_INSTRUMENTS={cfg.instruments_text}, "
            f"QR_MM_DATES/QR_START/QR_END, QR_ALPHA_OUT={cfg.out_root})"
        )
    if not with_checks:
        return pl.read_parquet(p)
    manifest = json.loads(p.with_name("manifest.json").read_text(encoding="utf-8"))
    return {
        "key": key,
        "dir": p.parent,
        "symbol_days": pl.read_parquet(p),
        "manifest": manifest,
        "checks": {},
    }


# ------------------------------------------------------------------- checks


def _table_verdict(df: pl.DataFrame) -> str:
    if df.height == 0:
        return "PASS"
    if (df["verdict"] == "FAIL").any():
        return "FAIL"
    if (df["verdict"] == "WARN").any():
        return "WARN"
    return "PASS"


def _row(check, verdict, message, **cols):
    return {"check": check, "verdict": verdict, "message": message, **cols}


def check_aggressor(cfg: RubFlowConfig, symbol_days: pl.DataFrame) -> pl.DataFrame:
    """Aggressor sanity: features buy/sell/unknown_aggr_volume per symbol-day.

    FAIL if unknown share > 5% or buy share outside [0.1, 0.9] (stale
    features -> run python/scripts/rebuild_features.py).
    """
    rows = []
    for r in symbol_days.filter(pl.col("symbol").is_not_null()).iter_rows(named=True):
        fp = (cfg.store / "features" / "bar=event" / f"market={r['market']}"
              / f"date={r['day']}" / "part-0.parquet")
        if not fp.exists():
            rows.append(_row("aggressor", "FAIL", "features missing", **r))
            continue
        f = data.load_packets(cfg.mcfg(r["market"], [r["symbol"]]), r["day"], r["symbol"],
                              ["ts_ns", "buy_aggr_volume", "sell_aggr_volume",
                               "unknown_aggr_volume"])
        buy, sell, unk = (int(f[c].sum()) for c in
                          ("buy_aggr_volume", "sell_aggr_volume", "unknown_aggr_volume"))
        tot = buy + sell + unk
        if tot == 0:
            rows.append(_row("aggressor", "WARN", "no trades", **r))
            continue
        unk_share, buy_share = unk / tot, buy / tot
        if unk_share > 0.05:
            v, m = "FAIL", (f"unknown share {unk_share:.3f} > 5% — fx features stale, "
                            "run python/scripts/rebuild_features.py")
        elif not 0.1 <= buy_share <= 0.9:
            v, m = "FAIL", (f"buy share {buy_share:.3f} outside [0.1, 0.9] — "
                            "features stale, run python/scripts/rebuild_features.py")
        else:
            v, m = "PASS", f"unknown={unk_share:.4f} buy={buy_share:.3f}"
        rows.append(_row("aggressor", v, m, **r))
    return pl.DataFrame(rows) if rows else pl.DataFrame(
        schema={"check": pl.String, "verdict": pl.String, "message": pl.String})


def check_ts_grid(cfg: RubFlowConfig, symbol_days: pl.DataFrame) -> pl.DataFrame:
    """Raw timestamp granularity per symbol-day (s2.ts_resolution)."""
    rows = []
    for r in symbol_days.filter(pl.col("symbol").is_not_null()).iter_rows(named=True):
        try:
            m = ts_resolution(cfg.store, r["market"], r["day"], r["symbol"])
        except Exception as exc:
            rows.append(_row("ts_grid", "WARN", f"{exc}", **r))
            continue
        v = "PASS" if m["packets"] else "WARN"
        rows.append(_row("ts_grid", v, f"sql_grid={m['sql_datetime_grid']:.2f}",
                         packets=m["packets"], whole_ms=m["whole_ms"],
                         gap_lt_1ms=m["gap_lt_1ms"], **r))
    return pl.DataFrame(rows)


def check_vol_coverage(cfg: RubFlowConfig, symbol_days: pl.DataFrame) -> pl.DataFrame:
    """Frozen-vol coverage per (instrument, day); WARN on zero coverage."""
    rows = []
    for r in symbol_days.iter_rows(named=True):
        cov = r["vol_coverage"]
        v = "PASS" if cov > 0 else "WARN"
        rows.append(_row("vol_coverage", v,
                         "no frozen vol for this day" if cov == 0 else "ok", **r))
    return pl.DataFrame(rows)


def _median_mids(cfg: RubFlowConfig, symbol_days: pl.DataFrame) -> dict:
    """Daily median mid per (market, day, symbol) from features bar=event."""
    out = {}
    for r in symbol_days.filter(pl.col("symbol").is_not_null()).iter_rows(named=True):
        try:
            f = data.load_packets(cfg.mcfg(r["market"], [r["symbol"]]), r["day"],
                                  r["symbol"], ["ts_ns", "mid", "tradable"])
            mid = f.filter(pl.col("tradable"))["mid"].drop_nulls()
            if mid.len():
                out[(r["instrument"], r["day"])] = float(mid.median())
        except Exception:
            pass
    return out


def check_price_scale(cfg: RubFlowConfig, symbol_days: pl.DataFrame) -> pl.DataFrame:
    """Cross-instrument price-scale check from daily median mids.

    Validates the toml multipliers: CR vs TOM within 3%, Si/1000 vs USDRUBF
    within 3%, implied USD/CNY = USDRUBF/TOM inside USDCNY_BAND.
    """
    mids = _median_mids(cfg, symbol_days)
    units = cfg.units()
    rows = []
    days_ = sorted(symbol_days["day"].unique().to_list())
    for d in days_:
        def mid(name):
            return mids.get((name, d))

        tom = mid("CNYRUB_TOM")
        cr = mid("CR")
        si, uf = mid("Si"), mid("USDRUBF")
        if tom and cr:
            dev = abs(cr / tom - 1)
            rows.append(_row("price_scale", "FAIL" if dev > PRICE_TOL else "PASS",
                             f"CR/TOM-1={dev:.4f}", day=d, pair="CR/CNYRUB_TOM"))
        if si and uf:
            si_div = units["Si"]["price_div"]
            dev = abs(si / si_div / uf - 1)
            rows.append(_row("price_scale", "FAIL" if dev > PRICE_TOL else "PASS",
                             f"Si/{si_div}/USDRUBF-1={dev:.4f}", day=d, pair="Si/USDRUBF"))
        if tom and uf:
            usdcny = uf / tom
            ok = USDCNY_BAND[0] <= usdcny <= USDCNY_BAND[1]
            rows.append(_row("price_scale", "PASS" if ok else "FAIL",
                             f"implied USD/CNY={usdcny:.4f}", day=d, pair="USDRUBF/CNYRUB_TOM"))
    return pl.DataFrame(rows)


def check_fees(cfg: RubFlowConfig) -> pl.DataFrame:
    """Maker/taker fee presence per instrument (WARN when absent)."""
    rows = []
    for inst in cfg.instruments:
        u = cfg.units().get(inst.name, {})
        has = "maker" in u and "taker" in u
        rows.append(_row("fees", "PASS" if has else "WARN",
                         "ok" if has else "fees missing",
                         instrument=inst.key, market=inst.market))
    return pl.DataFrame(rows)


# ------------------------------------------------------------------ run/load


def _alpha_cmd(cfg: RubFlowConfig, market: str, day: str, symbols: list[str],
               force: bool) -> list[str]:
    cmd = [str(cfg.qr_bin), "alpha", "events",
           "--store", str(cfg.store), "--market", market, "--date", day,
           "--symbols", ",".join(symbols), "--out", str(cfg.out_root),
           "--calendar", str(cfg.calendar), "--section-map", str(cfg.section_map)]
    if force:
        cmd.append("--force")
    return cmd


def run_events(cfg: RubFlowConfig, universe: pl.DataFrame, force: bool = False) -> None:
    """``qr alpha events`` per (market, common day) with the day's symbols."""
    u = universe.filter(pl.col("split").is_not_null())
    for (market, day), g in u.group_by(["market", "day"]):
        syms = sorted(g["symbol"].unique().to_list())
        cmd = _alpha_cmd(cfg, market, day, syms, force)
        print(f"[run_events] {market} {day}: {','.join(syms)}", flush=True)
        data._run_streaming(cmd, f"{market}/{day}")


def run_context(cfg: RubFlowConfig, universe: pl.DataFrame,
                force: bool = False) -> None:
    """``qr alpha context`` per common day (needs events + features)."""
    u = universe.filter(pl.col("split").is_not_null())
    for day in sorted(u["day"].unique().to_list()):
        cmd = [str(cfg.qr_bin), "alpha", "context",
               "--store", str(cfg.store), "--date", day,
               "--out", str(cfg.out_root)]
        if force:
            cmd.append("--force")
        print(f"[run_context] {day}", flush=True)
        data._run_streaming(cmd, day)


def load_context(cfg: RubFlowConfig, days: list[str] | None = None,
                 split: str | None = None) -> pl.DataFrame:
    """Context partitions joined with the events columns (one row/event)."""
    base = cfg.out_root / "context"
    parts = []
    for date_dir in sorted(base.glob("date=*")):
        d = date_dir.name.split("=", 1)[1]
        if days and d not in days:
            continue
        fp = date_dir / "part-0.parquet"
        if fp.exists():
            parts.append(pl.scan_parquet(fp))
    if not parts:
        raise FileNotFoundError(f"no context under {base} — run run_context")
    ctx = pl.concat(parts)
    ev = load_events(cfg)
    out = ctx.join(
        ev.lazy().select(
            "symbol", "ts_ns", "seq", "instrument", "market", "date",
            "msk_date", "split", "side", "qty", "levels", "levels_cleared",
            "n_trades", "n_makers", "vwap", "rest_qty", "phase", "tradable",
            "bid_px", "ask_px", "bid_px_post", "ask_px_post",
            "notional_rub", "notional_cny"),
        on=["symbol", "ts_ns", "seq"], how="left")
    if split:
        out = out.filter(pl.col("split") == split)
    return out.collect(engine="in-memory")


def expected_volume(ctx: pl.DataFrame, tod_min: int = 30) -> pl.DataFrame:
    """Baseline participation volume per (instrument, tod bucket, window).

    For an event at t, participation of instrument j in (t+5ms, t+w] is
    ``xvol_j_w - xvol_j_5ms``. The model = mean over the rows it is called
    on (call it on the DEV split only — leakage discipline) bucketed by
    (instrument j, tod_min-minute time-of-day, window w). Units = the
    instrument's native qty (lots or CNY). Columns:
    [inst, tod, w, exp_signed, exp_abs, n].
    """
    xcols = [c for c in ctx.columns if c.startswith("xvol_")]
    # time-of-day bucket in MSK (ts_ns is epoch ns): mod 24h + 3h shift
    tod = ((((pl.col("ts_ns") + 10_800_000_000_000) % 86_400_000_000_000)
            // (tod_min * 60_000_000_000))
           .cast(pl.Int32)).alias("tod")
    lf = ctx.lazy().select("ts_ns", tod, *xcols)
    rows = []
    for col in xcols:
        inst, w = col[len("xvol_"):].rsplit("_", 1)
        base = f"xvol_{inst}_5ms"
        if w == "5ms" or base not in ctx.columns:
            continue
        part = pl.col(col) - pl.col(base)
        rows.append(
            lf.group_by("tod").agg(
                part.mean().alias("exp_signed"),
                part.abs().mean().alias("exp_abs"),
                pl.len().alias("n"),
            ).with_columns(
                pl.lit(inst).alias("inst"), pl.lit(w).alias("w")))
    if not rows:
        return pl.DataFrame(
            schema={"inst": pl.String, "tod": pl.Int32, "w": pl.String,
                    "exp_signed": pl.Float64, "exp_abs": pl.Float64,
                    "n": pl.UInt32})
    return pl.concat(rows).collect(engine="in-memory").sort("inst", "tod", "w")


def _implied_usdcny(cfg: RubFlowConfig, ev: pl.DataFrame) -> dict:
    """Per-day USD/CNY implied by median pre-packet mids (USDRUBF / TOM)."""
    mids = (ev.filter(pl.col("bid_px").is_not_null() & pl.col("ask_px").is_not_null())
            .with_columns(((pl.col("bid_px") + pl.col("ask_px")) / 2e8).alias("mid"))
            .group_by("market", "date", "symbol").agg(pl.col("mid").median()))
    tom = mids.filter(pl.col("symbol") == "CNYRUB_TOM")
    uf = mids.filter(pl.col("symbol") == "USDRUBF")
    j = uf.join(tom.select("date", pl.col("mid").alias("tom_mid")), on="date")
    return {d: float(u / t) for d, u, t in
            j.select("date", "mid", "tom_mid").collect().iter_rows() if t}


def add_notional(ev: pl.DataFrame, units: dict, usdcny: dict) -> pl.DataFrame:
    """Notional columns from the toml unit table (pure, testable).

    notional_rub = qty * qty_base * vwap / price_div   (vwap in RUB per price_div base)
    notional_cny = qty * qty_base                      (CNY-base instruments)
                 = qty * qty_base * usdcny[date]       (USD-base; null if the day
                   has no implied USD/CNY = med USDRUBF mid / med CNYRUB_TOM mid)
    """
    ev = ev.with_columns(
        pl.col("instrument").map_elements(
            lambda i: units.get(i, {}).get("qty_base", 1), return_dtype=pl.Int64
        ).alias("_qb"),
        pl.col("instrument").map_elements(
            lambda i: units.get(i, {}).get("price_div", 1), return_dtype=pl.Int64
        ).alias("_pd"),
        pl.col("instrument").map_elements(
            lambda i: units.get(i, {}).get("base", "CNY"), return_dtype=pl.String
        ).alias("_base"),
        pl.col("date").replace_strict(
            {k: v for k, v in usdcny.items()}, default=None,
            return_dtype=pl.Float64,
        ).alias("_usdcny"),
    ).with_columns(
        (pl.col("qty") * pl.col("_qb") * pl.col("vwap") / pl.col("_pd"))
        .alias("notional_rub"),
        pl.when(pl.col("_base") == "USD")
        .then(pl.col("qty") * pl.col("_qb") * pl.col("_usdcny"))
        .otherwise(pl.col("qty") * pl.col("_qb"))
        .alias("notional_cny"),
    ).drop("_qb", "_pd", "_base", "_usdcny")
    return ev


def load_events(cfg: RubFlowConfig, days: list[str] | None = None,
                instruments: list[str] | None = None,
                split: str | None = None) -> pl.DataFrame:
    """All events partitions + instrument/notional/split columns."""
    universe = load_universe(cfg)
    units = cfg.units()
    base = cfg.out_root / "events"
    parts = []
    for market_dir in sorted(base.glob("market=*")):
        for date_dir in sorted(market_dir.glob("date=*")):
            d = date_dir.name.split("=", 1)[1]
            if days and d not in days:
                continue
            fp = date_dir / "part-0.parquet"
            if fp.exists():
                parts.append(pl.scan_parquet(fp))
    if not parts:
        raise FileNotFoundError(f"no events under {base} — run 01/run_events")
    ev = pl.concat(parts)
    u = universe.select("day", "market", "instrument", "symbol", "split")
    ev = ev.join(u.lazy(), left_on=["date", "market", "symbol"],
                 right_on=["day", "market", "symbol"], how="left")
    if instruments:
        ev = ev.filter(pl.col("instrument").is_in(instruments))
    if split:
        ev = ev.filter(pl.col("split") == split)
    ev = ev.with_columns(
        # MSK calendar date: futures partitions carry the previous evening.
        (((pl.col("ts_ns") + 10_800_000_000_000) // 86_400_000_000_000)
         .cast(pl.Int32).cast(pl.Date).dt.strftime("%Y-%m-%d")).alias("msk_date")
    )
    fx = _implied_usdcny(cfg, ev)
    ev = add_notional(ev, units, fx)
    return ev.collect(engine="in-memory")


def events_parity(cfg: RubFlowConfig, universe: pl.DataFrame) -> pl.DataFrame:
    """events_summary Σqty by side/unknown == features buy/sell/unknown_aggr_volume."""
    rows = []
    u = universe.filter(
        pl.col("symbol").is_not_null() & pl.col("split").is_not_null()
    )
    for (market, day), g in u.group_by(["market", "day"]):
        sp = (cfg.out_root / "events_summary" / f"market={market}"
              / f"date={day}" / "part-0.parquet")
        if not sp.exists():
            rows.append(_row("parity", "FAIL", "events_summary missing",
                             market=market, day=day, symbol=None))
            continue
        summ = pl.read_parquet(sp)
        for sym in g["symbol"].unique().to_list():
            s = summ.filter(pl.col("symbol") == sym)
            try:
                f = data.load_packets(
                    cfg.mcfg(market, [sym]), day, sym,
                    ["ts_ns", "buy_aggr_volume", "sell_aggr_volume",
                     "unknown_aggr_volume"])
            except Exception as exc:
                rows.append(_row("parity", "FAIL", f"features: {exc}",
                                 market=market, day=day, symbol=sym))
                continue
            got = {c: int(s[c].sum()) if s.height else 0 for c in
                   ("buy_aggr_qty", "sell_aggr_qty", "unknown_aggr_qty")}
            want = {"buy_aggr_qty": int(f["buy_aggr_volume"].sum()),
                    "sell_aggr_qty": int(f["sell_aggr_volume"].sum()),
                    "unknown_aggr_qty": int(f["unknown_aggr_volume"].sum())}
            bad = {k: (got[k], want[k]) for k in got if got[k] != want[k]}
            rows.append(_row("parity", "FAIL" if bad else "PASS",
                             f"mismatch {bad}" if bad else "ok",
                             market=market, day=day, symbol=sym))
    return pl.DataFrame(rows)


def _vol_metadata(cfg: RubFlowConfig) -> dict:
    p = cfg.vol_frozen / "RUN_METADATA.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {}


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            cwd=Path(__file__).resolve().parents[4],
        ).stdout.strip() or None
    except Exception:
        return None
