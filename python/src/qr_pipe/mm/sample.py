"""Multi-instrument sample builder for the vol notebooks.

One run covers several instruments across markets (default: fx
CNYRUB_TOM + CNY000000TOD, futures CNYRUBF + family "CR" front
contract). For every (instrument, raw partition date of its market in
range) build_sample keeps or drops the day with an explicit reason, so
weekend/holiday partitions and no-data days surface in SMP.report()
instead of crashing downstream cells.

Day-file semantics: a futures day partition D can hold the previous
evening session (MSK date of an earlier trading day) plus D itself.
prev_session_day therefore walks ALL store partitions strictly before D
(range-unlimited, at most 10) and returns the first one where the
chosen symbol has own-date trades -- weekend partitions that carry only
junk add/cancel events are skipped, and the Friday evening session
inside Monday's file is found via the Friday partition.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import date as _date
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import polars as pl

from . import clocks, data
from .config import MMConfig
from .tape import TRADE, RawTape

DEFAULT_INSTRUMENTS = (
    "fx:CNYRUB_TOM,fx:CNY000000TOD,futures:CNYRUBF,futures:CR")
MARKETS = ("fx", "futures")

MSK_OFFSET_NS = clocks.MSK_OFFSET_NS
DAY_NS = clocks.DAY_NS
_EPOCH_ORD = 719163  # toordinal() of 1970-01-01

_INDEX_SCHEMA = {"symbol": pl.String, "msk_date": pl.String,
                 "n_events": pl.Int64, "n_trades": pl.Int64}


@dataclass(frozen=True)
class Instrument:
    """One requested instrument: market + symbol or family name."""

    market: str
    name: str

    @property
    def key(self) -> str:
        return self.name


def parse_instruments(text) -> list[Instrument]:
    """Parse 'market:name,...' (or an iterable) into Instruments.

    Raises ValueError on a missing 'market:' prefix, an unknown market,
    or a duplicate key (names must be unique across the list)."""
    if isinstance(text, str):
        items = [x.strip() for x in text.split(",") if x.strip()]
    else:
        items = list(text)
    out = []
    for it in items:
        if isinstance(it, Instrument):
            out.append(it)
            continue
        if ":" not in str(it):
            raise ValueError(f"instrument {it!r} needs 'market:name'")
        market, name = str(it).split(":", 1)
        if market not in MARKETS:
            raise ValueError(f"unknown market {market!r} in {it!r} "
                             f"(expected one of {MARKETS})")
        out.append(Instrument(market, name))
    keys = [i.key for i in out]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate instrument keys: {keys}")
    return out


def matches(name: str, symbol: str) -> bool:
    """``name`` requests ``symbol``: exact match or family match
    (family 'CR' covers CRZ5/CRH6/...; family of non-futures = itself)."""
    return symbol == name or MMConfig.family(symbol) == name


def _ord(day: str) -> int:
    return _date.fromisoformat(day).toordinal()


def _msk_ord(ts_ns: np.ndarray) -> np.ndarray:
    return (np.asarray(ts_ns, dtype=np.int64) + MSK_OFFSET_NS) // DAY_NS


def keep_dates(day: str, prev: str | None) -> tuple[str, ...]:
    """MSK calendar dates kept by the session filter for partition ``day``."""
    return tuple(sorted(d for d in (day, prev) if d))


def msk_date_mask(ts_ns: np.ndarray, dates) -> np.ndarray:
    """Keep timestamps whose MSK calendar date is in ``dates``."""
    keep = {_ord(d) for d in dates}
    return np.isin(_msk_ord(ts_ns) + _EPOCH_ORD, sorted(keep))


# ------------------------------------------------------------- session clock

SESSIONS = ("morning", "main", "evening")


def active_sessions() -> tuple[str, ...]:
    """Sessions selected by ``QR_VOL_SESSIONS`` (comma list, default main)."""
    env = os.environ.get("QR_VOL_SESSIONS")
    names = tuple(x.strip() for x in env.split(",") if x.strip()) \
        if env else ("main",)
    bad = [s for s in names if s not in SESSIONS]
    if bad:
        raise ValueError(f"unknown session(s) {bad} in QR_VOL_SESSIONS "
                         f"(expected subset of {SESSIONS})")
    return names


@lru_cache(maxsize=8)
def _calendar_days(path_str: str) -> dict:
    try:
        return json.loads(Path(path_str).read_text(encoding="utf-8"))["days"]
    except Exception:
        return {}


def _default_calendar() -> Path:
    return Path(os.environ.get("QR_CALENDAR",
                               r"C:\QR_pipe\moex_schedule.json"))


def fx_main_window(day: str, calendar_path) -> tuple[int, int]:
    """(start_min, end_min) of the fx main session on ``day`` in minutes
    after MSK midnight. Falls back to 10:00-19:00 when the day or the
    fx/main entry is missing from the calendar."""
    secs = (_calendar_days(str(calendar_path)).get(day, {})
            .get("sections", {}).get("fx", {}).get("sessions") or [])
    for s in secs:
        if s.get("session") == "main":
            h0, m0 = (int(x) for x in s["start"].split(":"))
            h1, m1 = (int(x) for x in s["end"].split(":"))
            return 60 * h0 + m0, 60 * h1 + m1
    return 600, 1140


def session_labels(ts_ns: np.ndarray, day: str, prev: str | None,
                   calendar_path) -> np.ndarray:
    """Session label per timestamp: 'morning'/'main'/'evening' inside
    ``day`` split at that MSK date's fx main window; prev-date events
    (the previous session evening inside file ``day``) are 'evening'
    when at/after prev's fx main end; anything else '' (outside)."""
    ts = np.asarray(ts_ns, dtype=np.int64)
    msk = ts + MSK_OFFSET_NS
    ords = msk // DAY_NS
    clk = (msk % DAY_NS) // (60 * clocks.NS_PER_S)
    lab = np.full(len(ts), "", dtype="<U7")
    s0, s1 = fx_main_window(day, calendar_path)
    m = ords == (_ord(day) - _EPOCH_ORD)
    lab[m & (clk < s0)] = "morning"
    lab[m & (clk >= s0) & (clk < s1)] = "main"
    lab[m & (clk >= s1)] = "evening"
    if prev is not None:
        pm = ords == (_ord(prev) - _EPOCH_ORD)
        _, p1 = fx_main_window(prev, calendar_path)
        lab[pm & (clk >= p1)] = "evening"
    return lab


def session_mask(ts_ns: np.ndarray, day: str, prev: str | None,
                 sessions: Sequence[str] | None = None,
                 calendar_path=None) -> np.ndarray:
    """Keep timestamps whose session label is in ``sessions``
    (default: active_sessions())."""
    lab = session_labels(ts_ns, day, prev,
                         calendar_path or _default_calendar())
    return np.isin(lab, list(sessions or active_sessions()))


def session_filter(day: str, prev: str | None,
                   sessions: Sequence[str] | None = None,
                   calendar_path=None) -> Callable[[np.ndarray], np.ndarray]:
    """Closure ts_ns -> bool mask, for measure loaders."""
    cal = calendar_path or _default_calendar()
    sess = tuple(sessions) if sessions else active_sessions()

    def _f(ts_ns: np.ndarray) -> np.ndarray:
        return session_mask(ts_ns, day, prev, sess, cal)

    return _f


# ----------------------------------------------------------------- day index

def _raw_path(cfg: MMConfig, day: str) -> Path:
    return (cfg.store / "raw_events" / f"market={cfg.market}"
            / f"date={day}" / "part-0.parquet")


def _index_path(cfg: MMConfig, day: str) -> Path:
    return cfg.cache / "day_index" / f"market={cfg.market}" / f"{day}.parquet"


def _day_meta(cfg: MMConfig, rp: Path, day: str) -> tuple[dict, bool]:
    """({size, mtime_ns, symbols} of the raw partition, changed).

    Cached next to the day index; ``changed`` is True when the raw file
    size/mtime differs from the cache (index must be rebuilt)."""
    mp = _index_path(cfg, day).with_suffix(".json")
    st = rp.stat()
    meta = json.loads(mp.read_text()) if mp.exists() else None
    if meta and meta.get("size") == st.st_size \
            and meta.get("mtime_ns") == st.st_mtime_ns:
        return meta, False
    # `.unique().collect()` on these partitions panics the streaming engine
    syms = (
        pl.scan_parquet(rp).select("symbol").unique()
        .collect(engine="in-memory")["symbol"].cast(pl.String).to_list())
    meta = {"size": st.st_size, "mtime_ns": st.st_mtime_ns,
            "symbols": sorted(syms)}
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(meta))
    return meta, True


def day_symbols(cfg: MMConfig, day: str) -> list[str]:
    """All symbols in the day's raw_events partition (cached)."""
    rp = _raw_path(cfg, day)
    if not rp.exists():
        return []
    return list(_day_meta(cfg, rp, day)[0]["symbols"])


def _count_rows(rp: Path, symbols: list[str]) -> pl.DataFrame:
    """[symbol, msk_date, n_events, n_trades] for ``symbols`` in ``rp``."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    t = ds.dataset(str(rp), format="parquet").to_table(
        columns=["symbol", "ts_ns", "action", "trade_id"],
        filter=pc.field("symbol").isin(symbols))
    df = pl.from_arrow(t)
    if df.height == 0:
        return pl.DataFrame(schema=_INDEX_SCHEMA)
    df = df.with_columns(
        pl.col("symbol").cast(pl.String),
        ((pl.col("ts_ns").cast(pl.Int64) + MSK_OFFSET_NS) // DAY_NS
         + _EPOCH_ORD).alias("_ord"),
        ((pl.col("action") == TRADE) & pl.col("trade_id").is_not_null())
        .cast(pl.Int64).alias("_tr"))
    out = (df.group_by("symbol", "_ord")
           .agg(pl.len().alias("n_events"), pl.col("_tr").sum().alias("n_trades"))
           .sort("symbol", "_ord"))
    ords = out["_ord"].to_list()
    return out.with_columns(
        pl.Series("msk_date", [_date.fromordinal(o).isoformat() for o in ords])
    ).select("symbol", "msk_date", "n_events", "n_trades")


def day_index(cfg: MMConfig, day: str, names=()) -> pl.DataFrame:
    """Per-(symbol, msk_date) event/trade counts of the day's raw partition.

    Only symbols matching one of ``names`` (exact or family) are counted;
    a name-less call returns the cached index. Cached under
    cfg.cache/day_index; invalidated on raw file size/mtime change and
    extended (appended) when new matching symbols are requested."""
    empty = pl.DataFrame(schema=_INDEX_SCHEMA)
    rp = _raw_path(cfg, day)
    if not rp.exists():
        return empty
    cp = _index_path(cfg, day)
    meta, changed = _day_meta(cfg, rp, day)
    old = pl.read_parquet(cp) if cp.exists() and not changed else empty
    cands = [s for s in meta["symbols"] if any(matches(n, s) for n in names)]
    have = set(old["symbol"].to_list()) if old.height else set()
    missing = [s for s in cands if s not in have]
    if missing:
        add = _count_rows(rp, missing)
        old = pl.concat([old, add]) if old.height else add
        cp.parent.mkdir(parents=True, exist_ok=True)
        old.write_parquet(cp)
    elif not cp.exists() and old.height == 0:
        cp.parent.mkdir(parents=True, exist_ok=True)
        old.write_parquet(cp)
    if not cands:
        return empty
    return old.filter(pl.col("symbol").is_in(cands))


def prev_session_day(cfg: MMConfig, day: str, symbol: str) -> str | None:
    """Most recent store partition before ``day`` where ``symbol`` has
    own-date trades (msk_date == partition day). Walks ALL partitions of
    cfg.market strictly before ``day`` (ignores start/end/dates), at most
    10 back; returns None if none qualifies."""
    base = cfg.store / "raw_events" / f"market={cfg.market}"
    days = sorted(p.name.split("=", 1)[1]
                  for p in base.glob("date=*") if p.is_dir())
    for d in [d for d in days if d < day][-10:][::-1]:
        idx = day_index(cfg, d, (symbol,))
        if idx.height:
            own = idx.filter((pl.col("symbol") == symbol)
                             & (pl.col("msk_date") == d))["n_trades"].sum()
            if own and own > 0:
                return d
    return None


def load_tape(cfg: MMConfig, day: str, symbol: str,
              prev: str | None,
              sessions: Sequence[str] | None = None) -> RawTape:
    """Raw tape of one symbol-day masked to the active session window."""
    tape = data.load_raw_tape(cfg, day, symbol)
    return tape.subset(session_mask(tape.ts, day, prev, sessions,
                                    cfg.calendar))


# ------------------------------------------------------------------- sample

# Cache of symbol sets per partition, keyed by (path, size, mtime_ns).
# Scanning a whole parquet partition (e.g. top_of_book, multi-million rows)
# just to check one symbol is the dominant cost of build_sample with
# require=("tob",); files are shared per market-day, so the result is
# memoized and reused for every instrument on the same unchanged file.
_PART_SYMS_CACHE: dict[tuple[Path, int, int], frozenset[str]] = {}


def _partition_symbol_set(fp: Path) -> frozenset[str]:
    if not fp.exists():
        return frozenset()
    st = fp.stat()
    key = (fp, st.st_size, st.st_mtime_ns)
    got = _PART_SYMS_CACHE.get(key)
    if got is not None:
        return got
    # `.unique().collect()` on these large raw partitions can panic the
    # streaming engine, so force the in-memory engine for this small agg.
    syms = (pl.scan_parquet(fp).select("symbol").unique()
            .collect(engine="in-memory")["symbol"].cast(pl.String).to_list())
    got = frozenset(syms)
    _PART_SYMS_CACHE[key] = got
    return got


def _partition_has_symbol(fp: Path, symbol: str) -> bool:
    return symbol in _partition_symbol_set(fp)


SAMPLE_REL = Path("research") / "vol" / "sample"


class Sample:
    """Result of build_sample: one row per (instrument, partition date)."""

    def __init__(self, instruments: list[Instrument],
                 cfgs: dict[str, MMConfig], rows: pl.DataFrame,
                 min_trades: int):
        self.instruments = instruments
        self._cfgs = cfgs
        self.rows = rows
        self.min_trades = min_trades

    def cfg(self, market: str) -> MMConfig:
        return self._cfgs[market]

    def save(self, path: str | Path | None = None) -> Path:
        """Persist the validated sample so downstream notebooks can reload
        it with ``load_sample`` instead of re-scanning raw/tob/feature
        partitions on every kernel. Default path = cfg.store/research/vol/sample."""
        path = Path(path) if path is not None \
            else self._cfgs[next(iter(self._cfgs))].store / SAMPLE_REL
        path.mkdir(parents=True, exist_ok=True)
        self.rows.write_parquet(path / "rows.parquet")
        first = self._cfgs[next(iter(self._cfgs))]
        meta = {
            "instruments": [f"{i.market}:{i.name}" for i in self.instruments],
            "start": first.start,
            "end": first.end,
            "dates": list(first.dates) if first.dates else None,
            "min_trades": self.min_trades,
        }
        (path / "meta.json").write_text(json.dumps(meta, indent=1))
        return path

    @property
    def inst_keys(self) -> list[str]:
        return [i.key for i in self.instruments]

    def kept(self) -> pl.DataFrame:
        return self.rows.filter(pl.col("keep"))

    def days(self, inst: str) -> list[str]:
        """Kept partition dates of one instrument, sorted."""
        r = self.rows.filter((pl.col("inst") == inst) & pl.col("keep"))
        return sorted(r["date"].to_list())

    def items(self) -> list[tuple]:
        """(inst, market, symbol, day, prev) for kept rows, ordered by
        instrument list order then date."""
        out = []
        order = {k: i for i, k in enumerate(self.inst_keys)}
        for r in sorted(self.kept().iter_rows(named=True),
                        key=lambda r: (order[r["inst"]], r["date"])):
            out.append((r["inst"], r["market"], r["symbol"], r["date"],
                        r["prev_date"]))
        return out

    def folds(self, inst: str) -> list[tuple[str, str]]:
        """Consecutive pairs of kept days: [(d_i, d_{i+1}), ...]."""
        d = self.days(inst)
        return [(d[i], d[i + 1]) for i in range(len(d) - 1)]

    def report(self) -> None:
        r = self.rows
        print("=" * 72)
        print("SAMPLE REPORT")
        for inst in self.inst_keys:
            ri = r.filter(pl.col("inst") == inst)
            kept = ri.filter(pl.col("keep"))
            span = ""
            if kept.height:
                d = sorted(kept["date"].to_list())
                span = f"  [{d[0]} .. {d[-1]}]"
            print(f"{inst:<14} kept {kept.height:>3}  "
                  f"dropped {ri.height - kept.height:>3}{span}")
        drop = r.filter(~pl.col("keep"))
        if drop.height:
            print("\nDropped rows:")
            print(drop.select("date", "inst", "symbol", "n_trades",
                              "day_type", "reason"))
        for inst in self.instruments:
            ri = self.rows.filter((pl.col("inst") == inst.key)
                                  & pl.col("keep")).sort("date")
            syms = list(ri.select("date", "symbol").iter_rows())
            if len({s for _, s in syms}) > 1:
                changes = [(d, s) for i, (d, s) in enumerate(syms)
                           if i == 0 or s != syms[i - 1][1]]
                print(f"\nContract rolls for {inst.key}: "
                      + ", ".join(f"{d}->{s}" for d, s in changes))
        warn = r.filter((~pl.col("keep"))
                        & (pl.col("n_trades_outside")
                           + pl.col("n_trades_prev") > 0))
        if warn.height:
            print("\nWARNING: dropped partitions carrying trades of "
                  "another session (those trades are lost):")
            print(warn.select("date", "inst", "symbol", "n_trades",
                              "n_trades_prev", "n_trades_outside",
                              "reason"))
        warn2 = r.filter(pl.col("keep") & (pl.col("n_trades_outside") > 0))
        if warn2.height:
            print("\nWARNING: kept partitions with trades outside "
                  "day/prev session (dropped by the session mask):")
            print(warn2.select("date", "inst", "symbol",
                               "n_trades_outside"))
        print("=" * 72)


def _day_types(cfg: MMConfig) -> dict:
    try:
        return json.loads(Path(cfg.calendar).read_text(
            encoding="utf-8")).get("days", {})
    except Exception:
        return {}


def _mk_cfg(market: str, names, start, end, dates, root) -> MMConfig:
    """One cfg per market; market/symbols/dates assigned AFTER
    construction so exported QR_MM_* env vars cannot silently switch
    them."""
    cfg = MMConfig(root=Path(root) if root is not None
                   else Path(os.environ.get("QR_ROOT", r"C:\QR_pipe")))
    cfg.market = market
    cfg.symbols = tuple(names)
    cfg.start = start
    cfg.end = end
    cfg.dates = tuple(dates) if dates else None
    return cfg


def build_sample(instruments=None, start=None, end=None, dates=None,
                 min_trades=None, require=(), ensure=True,
                 root=None, common=None) -> Sample:
    """Keep/drop every (instrument, market partition date in range).

    Chosen symbol per day = candidate with most own-date trades (ties:
    lexicographic). Drop reasons, first that applies: "no_symbol",
    "no_own_trades", f"n_trades<{min_trades}", then per ``require`` item:
    "tob" -> no_tob, "event" -> no_features_event (built via
    data.ensure_features when ``ensure``), "bar1s" -> no_bar1s.

    ``common`` (default env QR_VOL_COMMON_DAYS=1): keep a date only if it
    is kept for EVERY instrument in the list (a market without that
    partition counts as unavailable); the other instruments' rows on such
    a date get reason "not_common(<missing insts>)". Features are only
    built for dates that can still become common."""
    text = instruments or os.environ.get("QR_VOL_INSTRUMENTS") \
        or DEFAULT_INSTRUMENTS
    insts = parse_instruments(text)
    if min_trades is None:
        min_trades = int(os.environ.get("QR_VOL_MIN_TRADES", "500"))
    if start is None:
        start = os.environ.get("QR_START")
    if end is None:
        end = os.environ.get("QR_END")
    if dates is None and os.environ.get("QR_MM_DATES"):
        dates = tuple(x.strip() for x in
                      os.environ["QR_MM_DATES"].split(",") if x.strip())
    require = tuple(require)
    if common is None:
        common = os.environ.get("QR_VOL_COMMON_DAYS", "1") not in ("0", "")
    all_keys = {i.key for i in insts}

    cfgs, market_days, dtypes = {}, {}, {}
    for m in dict.fromkeys(i.market for i in insts):
        names = [i.name for i in insts if i.market == m]
        c = _mk_cfg(m, names, start, end, dates, root)
        cfgs[m] = c
        market_days[m] = data.trading_days(c)
        dtypes[m] = _day_types(c)

    def part_fp(market, bar, day):
        if bar == "tob":
            return (cfgs[market].store / "top_of_book"
                    / f"market={market}" / f"date={day}" / "part-0.parquet")
        return (cfgs[market].store / "features" / f"bar={bar}"
                / f"market={market}" / f"date={day}" / "part-0.parquet")

    rows = []
    for inst in insts:
        cfg = cfgs[inst.market]
        names_m = [i.name for i in insts if i.market == inst.market]
        for day in market_days[inst.market]:
            idx = day_index(cfg, day, names_m)
            cands = []
            if idx.height:
                own_d = idx.filter(pl.col("msk_date") == day)
                for s in sorted(idx["symbol"].unique().to_list()):
                    if matches(inst.name, s):
                        own = int(own_d.filter(pl.col("symbol") == s)
                                  ["n_trades"].sum())
                        cands.append((s, own))
            if not cands:
                rows.append(dict(inst=inst.key, market=inst.market,
                                 symbol=None, date=day, prev_date=None,
                                 n_trades=0, n_trades_prev=0,
                                 n_trades_outside=0,
                                 day_type=dtypes[inst.market]
                                 .get(day, {}).get("day_type"),
                                 keep=False, reason="no_symbol"))
                continue
            cands.sort(key=lambda x: (-x[1], x[0]))
            sym, own = cands[0]
            prev = prev_session_day(cfg, day, sym)
            tot = int(idx.filter(pl.col("symbol") == sym)["n_trades"].sum())
            n_prev = int(idx.filter((pl.col("symbol") == sym)
                                    & (pl.col("msk_date") == (prev or "")))
                         ["n_trades"].sum()) if prev else 0
            rec = dict(inst=inst.key, market=inst.market, symbol=sym,
                       date=day, prev_date=prev, n_trades=own,
                       n_trades_prev=n_prev,
                       n_trades_outside=tot - own - n_prev,
                       day_type=dtypes[inst.market].get(day, {})
                       .get("day_type"),
                       keep=True, reason="")
            if own == 0:
                rec.update(keep=False, reason="no_own_trades")
            elif own < min_trades:
                rec.update(keep=False, reason=f"n_trades<{min_trades}")
            else:
                for req in require:
                    if req == "tob":
                        ok = _partition_has_symbol(
                            part_fp(inst.market, "tob", day), sym)
                        if not ok:
                            rec.update(keep=False, reason="no_tob")
                            break
                    elif req == "event":
                        ok = _partition_has_symbol(
                            part_fp(inst.market, "event", day), sym)
                        if not ok:
                            rec["needs_event"] = True
                            rec.update(keep=False,
                                       reason="no_features_event")
                            break
                    elif req == "bar1s":
                        ok = _partition_has_symbol(
                            part_fp(inst.market, "1s", day), sym)
                        if not ok:
                            rec.update(keep=False, reason="no_bar1s")
                            break
            rows.append(rec)

    if ensure and "event" in require:
        viable = {}
        for rec in rows:
            if rec["keep"] or rec.get("needs_event"):
                viable.setdefault(rec["date"], set()).add(rec["inst"])
        todo = {}
        for rec in rows:
            if common and viable.get(rec["date"], set()) != all_keys:
                continue
            if rec.get("needs_event") and rec["symbol"]:
                todo.setdefault((rec["market"], rec["date"]),
                                set()).add(rec["symbol"])
        by_market: dict = {}
        for (m, day), syms in sorted(todo.items()):
            by_market.setdefault(m, {})[day] = syms
        for m, day_syms in by_market.items():
            cfg = cfgs[m]
            saved = cfg.symbols
            cfg.symbols = tuple(sorted(set().union(*day_syms.values())))
            try:
                data.ensure_features_days(cfg, sorted(day_syms))
            finally:
                cfg.symbols = saved
            for day, syms in day_syms.items():
                for rec in rows:
                    if rec["market"] == m and rec["date"] == day \
                            and rec["symbol"] in syms \
                            and rec["reason"] == "no_features_event":
                        if _partition_has_symbol(
                                part_fp(m, "event", day), rec["symbol"]):
                            rec.update(keep=True, reason="")

    if common:
        ok = {}
        for rec in rows:
            if rec["keep"]:
                ok.setdefault(rec["date"], set()).add(rec["inst"])
        order = [i.key for i in insts]
        for rec in rows:
            miss = all_keys - ok.get(rec["date"], set())
            if rec["keep"] and miss:
                rec.update(keep=False, reason="not_common(" + ",".join(
                    k for k in order if k in miss) + ")")

    rows = [{k: v for k, v in r.items() if k != "needs_event"}
            for r in rows]
    frame = pl.DataFrame(rows, schema={
        "inst": pl.String, "market": pl.String, "symbol": pl.String,
        "date": pl.String, "prev_date": pl.String,
        "n_trades": pl.Int64, "n_trades_prev": pl.Int64,
        "n_trades_outside": pl.Int64, "day_type": pl.String,
        "keep": pl.Boolean, "reason": pl.String})
    return Sample(insts, cfgs, frame, min_trades)


def load_sample(path: str | Path | None = None, root=None) -> Sample:
    """Reload a sample previously written by ``Sample.save``.

    ``path`` defaults to the same store location used by save
    (cfg.store/research/vol/sample). Rebuilds per-market ``MMConfig``
    objects from the persisted meta so ``SMP.cfg(market)`` still works in
    downstream notebooks without any raw/tob/feature scanning."""
    if path is None:
        base = Path(root) if root is not None \
            else Path(os.environ.get("QR_ROOT", r"C:\QR_pipe"))
        path = base / "store" / SAMPLE_REL
    path = Path(path)
    rows = pl.read_parquet(path / "rows.parquet")
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    insts = [parse_instruments(x)[0] for x in meta["instruments"]]
    cfgs = {}
    for i in insts:
        if i.market in cfgs:
            continue
        c = _mk_cfg(i.market, [x.name for x in insts if x.market == i.market],
                    meta.get("start"), meta.get("end"), meta.get("dates"),
                    root)
        cfgs[i.market] = c
    return Sample(insts, cfgs, rows, meta.get("min_trades", 500))
