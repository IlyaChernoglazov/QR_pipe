"""Per symbol-day decision table + fill table (cached under cache/<fingerprint>/).

Backends:
    "python": everything in-process (tape.py numba replay).
    "rust":   `qr mm build` subprocess does grid + fill tape + dm targets and
              samples raw source columns; this module then applies the pointwise
              alpha expressions (alphas.add_alpha_columns) on the decision frame
              and drops the raw source columns -> identical canonical schema.

Pipeline per symbol-day:
    packets (features, symbol-filtered)
      -> alpha columns on packets (strictly causal, pre-sampling)
      -> MidPath (mid nulled on invalid book)
      -> epoch-aligned decision grid, backward as-of sampled on packets
      -> tape.build_fill_table (L3 replay, latency/lifetime)
      -> dm_<h> targets via MidPath.at(dec_ts, h)

Outputs:
    cache/<fp>/decisions/symbol=S/date=D.parquet          decision frame
    cache/<fp>/fills/symbol=S/date=D.parquet              FillTable rows (array cols)
    cache/<fp>/fills/symbol=S/date=D.meta.parquet         offsets + scalar counters
    cache/<fp>/fills/symbol=S/date=D.midpath.parquet      MidPath arrays

Heavy computation (decision build, fill tape) sits behind thin backend
functions taking backend="python" (today) so a Rust backend can slot in
without touching the file formats.
"""
from __future__ import annotations

import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import polars as pl

from . import alphas, data
from .config import MMConfig
from .markout import MidPath, duration_ns
from .tape import RawTape, build_fill_table

CORE_COLUMNS = [
    "ts_ns", "phase", "tradable", "bid_px", "ask_px", "bid_qty", "ask_qty",
    "spread", "mid", "microprice",
]


def _seg_ids(tradable: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """Segment ids: maximal runs of consecutive packets with equal (tradable, phase)."""
    new = np.ones(len(tradable), bool)
    new[1:] = (tradable[1:] != tradable[:-1]) | (phase[1:] != phase[:-1])
    return np.cumsum(new) - 1


def decision_grid(
    ts: np.ndarray,
    tradable: np.ndarray,
    seg_id: np.ndarray,
    seg_end: np.ndarray,
    valid: np.ndarray,
    decision_ns: int,
    warmup_ns: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Epoch-aligned grid kept per the protocol; returns (dec_ts, pkt_idx)."""
    if len(ts) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    t0 = -(-ts[0] // decision_ns) * decision_ns  # ceil to grid
    t1 = ts[-1] // decision_ns * decision_ns
    grid = np.arange(t0, t1 + decision_ns, decision_ns, dtype=np.int64)
    idx = np.searchsorted(ts, grid, "right") - 1
    ok = idx >= 0
    idx_c = np.clip(idx, 0, len(ts) - 1)
    seg_start = np.empty(len(ts), np.int64)
    starts = np.flatnonzero(np.r_[True, np.diff(seg_id) != 0])
    seg_start[:] = ts[starts][seg_id]
    ok &= tradable[idx_c]
    ok &= grid <= seg_end[idx_c]
    ok &= grid >= seg_start[idx_c] + warmup_ns
    ok &= valid[idx_c]
    return grid[ok], idx[ok]


def _valid_book(packets: pl.DataFrame) -> np.ndarray:
    bid = packets["bid_px"].to_numpy().astype("float64")
    ask = packets["ask_px"].to_numpy().astype("float64")
    both = (packets["bid_px"].is_not_null() & packets["ask_px"].is_not_null()).to_numpy()
    return both & (bid < ask)


def midpath_from_packets(packets: pl.DataFrame) -> MidPath:
    """MidPath with mid nulled where the book is invalid (crossed or one-sided)."""
    return MidPath.from_packets(
        packets["ts_ns"].cast(pl.Int64).to_numpy(),
        packets["mid"].to_numpy(),
        packets["tradable"].to_numpy(),
        packets["phase"].to_numpy(),
        valid=_valid_book(packets),
    )


def compute_fill_table(
    cfg: MMConfig,
    tape: RawTape,
    dec_ts: np.ndarray,
    ref_bid: np.ndarray,
    ref_ask: np.ndarray,
    tick_scaled: int,
    backend: str | None = None,
):
    """FillTable via the configured backend (thin seam; 'rust' slots in later)."""
    backend = backend or cfg.backend
    if backend != "python":
        raise NotImplementedError(f"fills backend {backend!r} not available")
    return build_fill_table(
        tape, dec_ts, ref_bid, ref_ask, tick_scaled,
        offsets=cfg.offsets,
        latency_ns=cfg.latency_ms * 1_000_000,
        lifetime_ns=cfg.lifetime_ms * 1_000_000,
    )


def tables_from_packets(
    cfg: MMConfig,
    day: str,
    symbol: str,
    packets: pl.DataFrame,
    tape: RawTape,
    backend: str | None = None,
) -> tuple[pl.DataFrame, "object", MidPath]:
    """(decision frame, FillTable, MidPath) for one symbol-day of packets+tape.

    This is the python implementation of the backend; the rust path bypasses
    it entirely (``_build_day_rust`` subprocess), so the fill table is always
    computed with the in-process tape replay here.
    """
    tick_px = cfg.tick(symbol)
    tick_scaled = cfg.tick_scaled(symbol)
    packets = packets.with_columns(pl.lit(tick_px).alias("_tick_px"))
    packets = alphas.add_alpha_columns(packets)

    midpath = midpath_from_packets(packets)
    ts = midpath.ts
    tradable = packets["tradable"].to_numpy()
    phase = packets["phase"].to_numpy()
    bid = packets["bid_px"].to_numpy().astype("float64")
    ask = packets["ask_px"].to_numpy().astype("float64")
    valid = _valid_book(packets)
    seg_id = _seg_ids(tradable, phase)

    dec_ts, idx = decision_grid(
        ts, tradable, seg_id, midpath.seg_end, valid,
        cfg.decision_ms * 1_000_000, int(cfg.warmup_s * 1_000_000_000),
    )

    ref_bid = packets["bid_px"].fill_null(0).to_numpy()[idx]
    ref_ask = packets["ask_px"].fill_null(0).to_numpy()[idx]
    ft = compute_fill_table(cfg, tape, dec_ts, ref_bid, ref_ask, tick_scaled,
                            backend="python")

    pkt_ts = ts[idx]
    mid = packets["mid"].to_numpy()[idx]
    cols: dict[str, object] = {
        "date": np.repeat(day, len(dec_ts)),
        "symbol": np.repeat(symbol, len(dec_ts)),
        "family": np.repeat(cfg.family(symbol), len(dec_ts)),
        "dec_ts": dec_ts,
        "pkt_ts": pkt_ts,
        "age_ns": dec_ts - pkt_ts,
        "seg": seg_id[idx].astype(np.int32),
        "phase": phase[idx],
        "ref_bid": ref_bid,
        "ref_ask": ref_ask,
        "tick": np.int64(tick_scaled),
        "mid": mid,
        "microprice_px": packets["microprice"].to_numpy()[idx] / 1e8,
    }
    # PACKET_ALPHA_NAMES already contains every expr-based alpha incl. all
    # conditioning columns (spread_ticks among them)
    for name in alphas.PACKET_ALPHA_NAMES:
        cols[name] = packets[name].to_numpy()[idx].astype(np.float32)

    for h in cfg.horizons:
        if h == "0":
            continue
        m = midpath.at(dec_ts, duration_ns(h))
        cols[f"dm_{h}"] = ((m - mid) / tick_px).astype(np.float32)

    df = pl.DataFrame(cols)
    return df, ft, midpath


def decisions_path(cfg: MMConfig, symbol: str, day: str) -> Path:
    return cfg.cache_dir("decisions") / f"symbol={symbol}" / f"date={day}.parquet"


def fills_path(cfg: MMConfig, symbol: str, day: str) -> Path:
    return cfg.cache_dir("fills") / f"symbol={symbol}" / f"date={day}.parquet"


def fills_meta_path(cfg: MMConfig, symbol: str, day: str) -> Path:
    return fills_path(cfg, symbol, day).with_suffix(".meta.parquet")


def midpath_path(cfg: MMConfig, symbol: str, day: str) -> Path:
    return fills_path(cfg, symbol, day).with_suffix(".midpath.parquet")


def fills_exist(cfg: MMConfig, symbol: str, day: str) -> bool:
    return (fills_path(cfg, symbol, day).exists()
            and fills_meta_path(cfg, symbol, day).exists()
            and midpath_path(cfg, symbol, day).exists())


def _write_fills(cfg: MMConfig, symbol: str, day: str, ft, midpath: MidPath) -> None:
    """Persist FillTable + MidPath as parquet (stable backend-independent format).

    fills parquet: one row per decision; per-side arrays as fixed-size list
    columns ordered like cfg.offsets. meta parquet: single row of scalars.
    """
    frame = pl.DataFrame({
        "dec_ts": ft.dec_ts,
        "join_idx": ft.join_idx,
        "ahead_bid": ft.ahead[:, 0, :].astype(np.int32),
        "ahead_ask": ft.ahead[:, 1, :].astype(np.int32),
        "fill_tt_bid": ft.fill_tt[:, 0, :],
        "fill_tt_ask": ft.fill_tt[:, 1, :],
        "fill_l3_bid": ft.fill_l3[:, 0, :],
        "fill_l3_ask": ft.fill_l3[:, 1, :],
    })
    frame.write_parquet(fills_path(cfg, symbol, day))
    pl.DataFrame({
        "offsets": pl.Series([np.asarray(ft.offsets, dtype=np.int32)]),
        "passive_fills": [int(ft.passive_fills)],
        "unknown_legs": [int(ft.unknown_legs)],
    }).write_parquet(fills_meta_path(cfg, symbol, day))
    pl.DataFrame({
        "ts": midpath.ts,
        "mid": midpath.mid,
        "seg_end": midpath.seg_end,
    }).write_parquet(midpath_path(cfg, symbol, day))


def _apply_alpha_exprs(cfg: MMConfig, symbol: str, df: pl.DataFrame) -> pl.DataFrame:
    """Pointwise alpha expressions on a decision frame carrying raw source cols.

    Used after the rust backend writes sampled source columns; drops the raw
    sources afterwards so the canonical schema matches the python backend.
    """
    df = df.with_columns(pl.lit(cfg.tick(symbol)).alias("_tick_px"))
    df = alphas.add_alpha_columns(df)
    df = df.with_columns([pl.col(n).cast(pl.Float32)
                          for n in alphas.PACKET_ALPHA_NAMES if n in df.columns])
    # mid is both a canonical output and a source column -> keep it
    drop = [c for c in alphas.SOURCE_COLUMNS if c in df.columns and c != "mid"]
    return df.drop(drop + ["_tick_px"])


def _build_day_rust(cfg: MMConfig, day: str, symbol: str,
                    cross_symbol: str | None) -> Path:
    """`qr mm build` subprocess, then apply pointwise alphas in-place."""
    cfg.write_mm_toml()
    cmd = [
        str(cfg.qr_bin), "mm", "build",
        "--store", str(cfg.store),
        "--market", cfg.market,
        "--date", day,
        "--symbol", symbol,
        "--cache", str(cfg.cache_dir()),
        "--config", str(cfg.mm_toml_path()),
        "--spec", str(cfg.spec),
    ]
    if cross_symbol:
        cmd += ["--cross-symbol", cross_symbol]
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"qr mm build failed for {day} {symbol}:\n{r.stdout}\n{r.stderr}")
    p = decisions_path(cfg, symbol, day)
    df = _apply_alpha_exprs(cfg, symbol, pl.read_parquet(p))
    df.write_parquet(p)
    meta = pl.read_parquet(fills_meta_path(cfg, symbol, day))
    print(f"[build_day] {day} {symbol} (rust): {df.height} decisions, "
          f"{int(meta['passive_fills'][0])} passive fills in "
          f"{time.monotonic()-t0:.1f}s")
    return p


def build_day(cfg: MMConfig, day: str, symbol: str,
              backend: str | None = None,
              cross_symbol: str | None = None) -> Path | None:
    """Build+ cache the decision frame and fill table for one symbol-day."""
    backend = backend or cfg.backend
    out_d = decisions_path(cfg, symbol, day)
    if out_d.exists() and fills_exist(cfg, symbol, day):
        return out_d
    present = data.raw_symbols(cfg, day)
    if symbol not in present:
        return None
    if backend == "rust":
        return _build_day_rust(cfg, day, symbol, cross_symbol)
    t0 = time.monotonic()
    needed = sorted(set(CORE_COLUMNS) | set(alphas.SOURCE_COLUMNS) | {"n_trades"})
    packets = data.load_packets(cfg, day, symbol, needed)
    tape = data.load_raw_tape(cfg, day, symbol)
    df, ft, midpath = tables_from_packets(cfg, day, symbol, packets, tape,
                                          backend=backend)
    out_d.parent.mkdir(parents=True, exist_ok=True)
    fills_path(cfg, symbol, day).parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(out_d)
    _write_fills(cfg, symbol, day, ft, midpath)
    print(f"[build_day] {day} {symbol}: {df.height} decisions, "
          f"{ft.passive_fills} passive fills in {time.monotonic()-t0:.1f}s")
    return out_d


def _cross_pairs(symbol_days: pl.DataFrame) -> dict[tuple[str, str], str]:
    """(date, symbol) -> other family's front-contract symbol on the same day."""
    rows = symbol_days.select(["date", "family", "symbol"]).iter_rows()
    by_day: dict[str, list[tuple[str, str]]] = {}
    for d, fam, sym in rows:
        by_day.setdefault(d, []).append((fam, sym))
    out = {}
    for d, lst in by_day.items():
        for fam, sym in lst:
            other = next((s for f, s in lst if f != fam), None)
            if other is not None:
                out[(d, sym)] = other
    return out


def build_range(cfg: MMConfig, symbol_days: pl.DataFrame,
                backend: str | None = None) -> None:
    """Pool over symbol-days (features ensured sequentially beforehand)."""
    backend = backend or cfg.backend
    cross = _cross_pairs(symbol_days) if backend == "rust" else {}
    pairs = [(r["date"], r["symbol"]) for r in symbol_days.iter_rows(named=True)]
    days = sorted({d for d, _ in pairs})
    for d in days:
        data.ensure_features(cfg, d)
    todo = [(d, s) for d, s in pairs
            if not (decisions_path(cfg, s, d).exists() and fills_exist(cfg, s, d))]
    print(f"[build_range] {len(pairs)} symbol-days, {len(todo)} to build")
    if not todo:
        return
    if cfg.n_jobs <= 1:
        for d, s in todo:
            build_day(cfg, d, s, backend=backend,
                      cross_symbol=cross.get((d, s)))
        return
    errors = []
    with Pool(cfg.n_jobs) as pool:
        for i, res in enumerate(pool.imap_unordered(
                _build_one, [(cfg, d, s, cross.get((d, s)), backend)
                             for d, s in todo])):
            if res[2]:
                errors.append(res)
            print(f"[build_range] {i+1}/{len(todo)} done {res[0]} {res[1]}"
                  + (f" ERROR {res[2]}" if res[2] else ""))
    if errors:
        raise RuntimeError(f"build_range failures: {errors}")


def _build_one(args):
    cfg, day, symbol, cross_symbol, backend = args
    try:
        build_day(cfg, day, symbol, backend=backend, cross_symbol=cross_symbol)
    except Exception as exc:  # keep the pool alive; surface the failure
        return (day, symbol, repr(exc))
    return (day, symbol, None)


def load_decisions(cfg: MMConfig, symbol_days: pl.DataFrame, columns=None) -> pl.LazyFrame:
    """Lazy scan of cached decision frames for the given symbol-days."""
    paths = []
    for r in symbol_days.iter_rows(named=True):
        p = decisions_path(cfg, r["symbol"], r["date"])
        if p.exists():
            paths.append(str(p))
    if not paths:
        return pl.LazyFrame()
    return pl.scan_parquet(paths)


def load_fills(cfg: MMConfig, day: str, symbol: str):
    """Rebuild (FillTable, MidPath) from the cached fills/midpath parquets."""
    from .tape import FillTable

    p = fills_path(cfg, symbol, day)
    if not fills_exist(cfg, symbol, day):
        raise FileNotFoundError(f"fills missing: {p}")
    f = pl.read_parquet(p)
    meta = pl.read_parquet(fills_meta_path(cfg, symbol, day))
    mpf = pl.read_parquet(midpath_path(cfg, symbol, day))

    def _arr(col: str) -> np.ndarray:
        return np.asarray(f[col].to_list())

    ft = FillTable(
        dec_ts=f["dec_ts"].to_numpy(),
        join_idx=f["join_idx"].to_numpy(),
        offsets=np.asarray(meta["offsets"].to_list()[0], dtype=np.int64),
        ahead=np.stack([_arr("ahead_bid"), _arr("ahead_ask")], axis=1).astype(np.int64),
        fill_tt=np.stack([_arr("fill_tt_bid"), _arr("fill_tt_ask")], axis=1),
        fill_l3=np.stack([_arr("fill_l3_bid"), _arr("fill_l3_ask")], axis=1),
        passive_fills=int(meta["passive_fills"][0]),
        unknown_legs=int(meta["unknown_legs"][0]),
    )
    mp = MidPath(ts=mpf["ts"].to_numpy(), mid=mpf["mid"].to_numpy(),
                 seg_end=mpf["seg_end"].to_numpy())
    return ft, mp


def add_cross_alphas(df: pl.DataFrame, other: MidPath | None) -> pl.DataFrame:
    """Attach cross-family alpha columns (xret_*, basis_dev) at decision level.

    ``other`` is the sibling family's front-contract MidPath for the same day;
    None -> all-null columns. df must be a single symbol-day, dec_ts-ascending,
    carrying dec_ts, mid, tick, seg columns.
    """
    n = df.height
    for name in ("xret_100ms", "xret_1s", "xret_5s", "basis_dev"):
        if name in df.columns:
            df = df.drop(name)
    if other is None or len(other.ts) == 0 or n == 0:
        return df.with_columns(
            [pl.lit(None, dtype=pl.Float32).alias(c) for c in
             ("xret_100ms", "xret_1s", "xret_5s", "basis_dev")]
        )
    dec = df["dec_ts"].to_numpy()
    mid = df["mid"].to_numpy()
    tick_px = df["tick"].to_numpy() / 1e8
    mo_t = other.at(dec, 0)
    out = {}
    for name, w in (("xret_100ms", 100_000_000), ("xret_1s", 1_000_000_000), ("xret_5s", 5_000_000_000)):
        mo_w = other.at(dec - w, 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[name] = ((np.log(mo_t) - np.log(mo_w)) * mid / tick_px).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.log(mid) - np.log(mo_t)
    # deviation from rolling 5-min mean of b inside the same segment
    seg = df["seg"].to_numpy()
    dev = np.full(n, np.nan, np.float64)
    left = 0
    sacc = 0.0
    scnt = 0
    WINDOW = 300_000_000_000  # 5 min
    for i in range(n):
        if i > 0 and seg[i] != seg[i - 1]:
            left = i
            sacc = 0.0
            scnt = 0
        if np.isfinite(b[i]):
            sacc += b[i]
            scnt += 1
        while left < i and (seg[left] != seg[i] or dec[left] < dec[i] - WINDOW):
            if np.isfinite(b[left]):
                sacc -= b[left]
                scnt -= 1
            left += 1
        if scnt > 0 and np.isfinite(b[i]):
            dev[i] = b[i] - sacc / scnt
    out["basis_dev"] = (dev * mid / tick_px).astype(np.float32)
    return df.with_columns([pl.Series(name, v).alias(name) for name, v in out.items()])
