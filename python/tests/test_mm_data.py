"""Data-layer tests: quick_check gates, universe helpers, config, MidPath."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from qr_pipe.mm import checks, data, midpath
from qr_pipe.mm.config import MMConfig

S = 1_000_000_000
MM_TICK = 100_000_000  # scaled tick == 1 price unit


def mk_packets(n=10, mid0=100.0, step=1.0, start_s=1, phase="m"):
    """Synthetic packet frame."""
    ts = (np.arange(n) + start_s) * S
    mid = mid0 + np.arange(n) * step
    return pl.DataFrame({
        "ts_ns": ts, "phase": np.array([phase] * n), "tradable": np.array([True] * n),
        "bid_px": ((mid - 1.0) * 1e8).astype(np.int64),
        "ask_px": ((mid + 1.0) * 1e8).astype(np.int64),
        "spread": np.full(n, 2 * MM_TICK, np.int64),
        "mid": mid, "microprice": ((mid + 0.1) * 1e8).astype(np.int64),
        "bid_qty": np.full(n, 10, np.int64), "ask_qty": np.full(n, 10, np.int64),
        "crossed": np.array([False] * n), "n_trades": np.full(n, 10, np.int64),
    })


def mk_cfg(tmp_path=None, **kw):
    if tmp_path is not None:
        spec = tmp_path / "instrument_spec.json"
        if not spec.exists():
            spec.write_text('{"default_tick": 1.0, "symbols": {}, "prefixes": {}}')
        kw["root"] = tmp_path
        kw["spec_file"] = spec
    else:
        import tempfile
        root = Path(tempfile.mkdtemp(prefix="mm_test_"))
        (root / "instrument_spec.json").write_text(
            '{"default_tick": 1.0, "symbols": {}, "prefixes": {}}')
        kw["root"] = root
    return MMConfig(**kw)


def test_quick_check_gates():
    cfg = mk_cfg(min_trades=50)
    good = mk_packets(n=20)
    m = checks._metrics(good, MM_TICK)
    ok, reason = checks._verdict(m, cfg)
    assert ok, reason
    assert m["n_trades"] == 200 and m["ts_strictly_increasing"]

    crossed = good.with_columns(
        pl.when(pl.arange(0, pl.len()) < 4).then(True).otherwise(pl.col("crossed")).alias("crossed"))
    ok, reason = checks._verdict(checks._metrics(crossed, MM_TICK), cfg)
    assert not ok and "bad_book" in reason

    locked = good.with_columns(pl.when(pl.arange(0, pl.len()) < 4).then(0).otherwise(pl.col("spread")).alias("spread"))
    ok, reason = checks._verdict(checks._metrics(locked, MM_TICK), cfg)
    assert not ok and "bad_book" in reason

    offgrid = good.with_columns((pl.col("bid_px") + MM_TICK // 2).alias("bid_px"))
    ok, reason = checks._verdict(checks._metrics(offgrid, MM_TICK), cfg)
    assert not ok and "offgrid" in reason

    one_sided = good.with_columns(
        pl.when(pl.arange(0, pl.len()) < 4).then(None).otherwise(pl.col("ask_px")).alias("ask_px"))
    ok, reason = checks._verdict(checks._metrics(one_sided, MM_TICK), cfg)
    assert not ok and "one_sided" in reason

    bad_ts = good.with_columns(pl.col("ts_ns").reverse())
    ok, reason = checks._verdict(checks._metrics(bad_ts, MM_TICK), cfg)
    assert not ok and "ts_not_increasing" in reason

    few = mk_packets(n=2)
    ok, reason = checks._verdict(checks._metrics(few, MM_TICK), cfg)
    assert not ok and "n_trades" in reason


def test_universe_key_and_roundtrip(tmp_path):
    cfg = mk_cfg(tmp_path, min_trades=50)
    cfg.symbols = ("SiH6", "USDRUBF")
    days = ["2025-01-13", "2025-01-14"]
    k1 = checks.universe_key(cfg, days)
    assert k1 == checks.universe_key(cfg, list(reversed(days)))
    cfg2 = mk_cfg(tmp_path)
    cfg2.symbols = ("SiH6",)
    assert checks.universe_key(cfg2, days) != k1

    quality = pl.DataFrame({"date": days * 2,
                            "symbol": ["SiH6", "SiH6", "USDRUBF", "USDRUBF"],
                            "n_trades": [100] * 4, "pass": [True] * 4})
    sd = data.select_symbol_days(cfg, quality)
    p = checks.save_universe(cfg, days, quality, sd)
    assert p.exists() and p.with_suffix(".json").exists()
    with pytest.raises(FileNotFoundError):
        checks.load_universe(cfg)  # trading_days() reads the (empty) store
    # seed a store partition so trading_days returns our days
    base = cfg.store / "raw_events" / "market=futures"
    for d in days:
        (base / f"date={d}").mkdir(parents=True, exist_ok=True)
        pl.DataFrame({"symbol": ["SiH6"]}).write_parquet(base / f"date={d}" / "part-0.parquet")
    back = checks.load_universe(cfg)
    assert back.equals(sd)


def test_select_symbol_days_front_contract():
    cfg = mk_cfg()
    quality = pl.DataFrame({
        "date": ["2025-01-13"] * 3 + ["2025-01-14"] * 2,
        "symbol": ["SiH5", "SiM5", "USDRUBF", "SiM5", "USDRUBF"],
        "n_trades": [100, 500, 7000, 900, 8000],
        "pass": [True] * 5,
    })
    sd = data.select_symbol_days(cfg, quality)
    got = {(r["date"], r["family"]): r["symbol"] for r in sd.iter_rows(named=True)}
    assert got == {("2025-01-13", "Si"): "SiM5",
                   ("2025-01-13", "USDRUBF"): "USDRUBF",
                   ("2025-01-14", "Si"): "SiM5",
                   ("2025-01-14", "USDRUBF"): "USDRUBF"}


def test_valid_book_and_seg_ids():
    packets = pl.DataFrame({
        "bid_px": [100.0, 100.0, None, 102.0],
        "ask_px": [101.0, 101.0, 101.0, 101.0],
        "tradable": [True, True, True, True],
        "phase": ["m", "m", "c", "c"],
    })
    assert data.valid_book(packets).tolist() == [True, True, False, False]
    seg = data.seg_ids(packets["tradable"].to_numpy(), packets["phase"].to_numpy())
    assert seg.tolist() == [0, 0, 1, 1]
    trad2 = np.array([True, True, False, True])
    seg = data.seg_ids(trad2, packets["phase"].to_numpy())
    assert seg.tolist() == [0, 0, 1, 2]


def test_config_env_and_family_tick(tmp_path, monkeypatch):
    cfg = mk_cfg(tmp_path)
    monkeypatch.setenv("QR_MM_SYMBOLS", "SiH6, USDRUBF")
    monkeypatch.setenv("QR_START", "2025-01-13")
    monkeypatch.setenv("QR_END", "2025-01-17")
    monkeypatch.setenv("QR_MM_DATES", "2025-01-13,2025-01-14")
    c2 = MMConfig(root=cfg.root, spec_file=cfg.spec_file)
    assert c2.symbols == ("SiH6", "USDRUBF")
    assert c2.start == "2025-01-13" and c2.end == "2025-01-17"
    assert c2.dates == ("2025-01-13", "2025-01-14")
    assert MMConfig.family("SiH6") == "Si"
    assert MMConfig.family("USDRUBF") == "USDRUBF"
    assert cfg.tick("X") == 1.0 and cfg.tick_scaled("X") == MM_TICK


def test_midpath_at_segment_bounds():
    packets = mk_packets(n=6)
    mp = midpath.midpath_from_packets(packets)
    ts = packets["ts_ns"].to_numpy()
    # h=0: mid as of t
    assert np.allclose(mp.at(ts), packets["mid"].to_numpy())
    # h=1s stays inside the segment; h=10s leaves it -> nan
    out = mp.at(ts[:3], midpath.duration_ns("1s"))
    assert np.allclose(out, packets["mid"].to_numpy()[1:4])
    assert np.isnan(mp.at(ts[0], midpath.duration_ns("1m")))
    assert midpath.duration_ns("250ms") == 250_000_000
    assert midpath.duration_ns("0") == 0


def test_quick_check_gap_warn(tmp_path):
    cfg = mk_cfg(tmp_path, symbols=("XX",), min_trades=0)
    day = "2025-01-13"
    raw = cfg.store / "raw_events" / f"market={cfg.market}" / f"date={day}"
    raw.mkdir(parents=True)
    pl.DataFrame({"symbol": ["XX"]}).write_parquet(raw / "part-0.parquet")
    pk = mk_packets(n=10, start_s=1)
    # 2-hour hole inside the tradable segment
    ts = pk["ts_ns"].to_numpy().copy()
    ts[5:] += 7200 * S
    pk = pk.with_columns(pl.Series("ts_ns", ts), pl.lit("XX").alias("symbol"))
    feat = cfg.store / "features" / "bar=event" / f"market={cfg.market}" / f"date={day}"
    lab = cfg.store / "labels" / "bar=event" / f"market={cfg.market}" / f"date={day}"
    feat.mkdir(parents=True); lab.mkdir(parents=True)
    pk.write_parquet(feat / "part-0.parquet")
    pl.DataFrame({"symbol": ["XX"]}).write_parquet(lab / "part-0.parquet")
    q = checks.quick_check(cfg, [day])
    assert q.height == 1 and bool(q["gap_warn"][0]) and bool(q["pass"][0])
    # a normal day (no big gap) must not warn
    (cfg.cache / "quality.parquet").unlink()
    pk2 = mk_packets(n=10, start_s=1).with_columns(pl.lit("XX").alias("symbol"))
    pk2.write_parquet(feat / "part-0.parquet")
    q2 = checks.quick_check(cfg, [day])
    assert not bool(q2["gap_warn"][0])


def test_quick_check_force_recomputes(tmp_path):
    cfg = mk_cfg(tmp_path, symbols=("XX",), min_trades=0)
    day = "2025-01-13"
    raw = cfg.store / "raw_events" / f"market={cfg.market}" / f"date={day}"
    raw.mkdir(parents=True)
    pl.DataFrame({"symbol": ["XX"]}).write_parquet(raw / "part-0.parquet")
    feat = cfg.store / "features" / "bar=event" / f"market={cfg.market}" / f"date={day}"
    lab = cfg.store / "labels" / "bar=event" / f"market={cfg.market}" / f"date={day}"
    feat.mkdir(parents=True); lab.mkdir(parents=True)

    # first run populates the cache with an offgrid row
    bad = mk_packets(n=10).with_columns(
        (pl.col("bid_px") + MM_TICK // 2).alias("bid_px"),
        pl.lit("XX").alias("symbol"),
    )
    bad.write_parquet(feat / "part-0.parquet")
    pl.DataFrame({"symbol": ["XX"]}).write_parquet(lab / "part-0.parquet")
    q1 = checks.quick_check(cfg, [day])
    assert q1.height == 1 and not bool(q1["pass"][0])

    # replace partitions with on-grid packets; without force the cached row
    # (still offgrid) survives, with force it is recomputed
    good = mk_packets(n=10).with_columns(pl.lit("XX").alias("symbol"))
    good.write_parquet(feat / "part-0.parquet")
    pl.DataFrame({"symbol": ["XX"]}).write_parquet(lab / "part-0.parquet")

    q_cached = checks.quick_check(cfg, [day])
    assert not bool(q_cached["pass"][0])  # stale offgrid row from cache

    q_force = checks.quick_check(cfg, [day], force=True)
    assert q_force.height == 1 and bool(q_force["pass"][0])
