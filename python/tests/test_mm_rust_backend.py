"""Rust-backend parity: `qr mm build` / `qr mm markout` on a synthetic store.

Builds a tiny store (features + raw_events partitions) under tmp_path, runs the
rust backend via subprocess and compares against the in-process python
implementation. Skipped entirely when the qr binary lacks `qr mm`.
"""
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from conftest import MM_TICK, mk_tape
from qr_pipe.mm import decisions
from qr_pipe.mm.alphas import SOURCE_COLUMNS
from qr_pipe.mm.config import MMConfig, _rust_probe
from qr_pipe.mm.markout import day_sums, quote_markouts
from qr_pipe.mm.tape import ADD, TRADE

from test_mm_pipeline import mk_cfg, mk_packets

S = 1_000_000_000
DAY, SYM = "d", "X"


def _qr_ok(cfg: MMConfig) -> bool:
    return cfg.qr_bin.exists() and _rust_probe(cfg.qr_bin)


def _write_store(root: Path, packets: pl.DataFrame, tape_rows) -> None:
    feat = root / "store" / "features" / "bar=event" / "market=futures" / f"date={DAY}"
    feat.mkdir(parents=True)
    packets.with_columns(pl.lit(SYM).alias("symbol")).write_parquet(feat / "part-0.parquet")
    raw = root / "store" / "raw_events" / "market=futures" / f"date={DAY}"
    raw.mkdir(parents=True)
    n = len(tape_rows)
    u64 = lambda vals: pl.Series(vals, dtype=pl.UInt64)  # noqa: E731
    pl.DataFrame({
        "symbol": [SYM] * n,
        "seq": u64(range(n)),
        "ts_ns": np.array([e[0] for e in tape_rows], np.int64),
        "action": np.array([e[1] for e in tape_rows], np.int32),
        "side": [e[2] for e in tape_rows],
        "order_id": u64([e[3] if e[3] >= 0 else None for e in tape_rows]),
        "price": np.array([int(round(e[4] * MM_TICK)) for e in tape_rows], np.int64),
        "volume": np.array([e[5] for e in tape_rows], np.int64),
        "trade_id": u64([e[6] if e[6] >= 0 else None for e in tape_rows]),
        "trade_price": np.array([int(round(e[7] * MM_TICK)) for e in tape_rows], np.int64),
    }).write_parquet(raw / "part-0.parquet")


def _run_mm(cfg: MMConfig, args: list[str]) -> None:
    r = subprocess.run([str(cfg.qr_bin), "mm", *args],
                       capture_output=True, text=True)
    assert r.returncode == 0, f"{r.stdout}\n{r.stderr}"


@pytest.fixture
def store_cfg(tmp_path):
    cfg = mk_cfg(tmp_path, symbols=(SYM,), backend="python")
    if not _qr_ok(cfg):
        pytest.skip("qr binary without `mm` subcommand")
    packets = mk_packets()
    # book: bid 99 / ask 101 at 0.5s; a two-leg trade lifting the ask at 1.5s
    tape_rows = [
        (500_000_000, ADD, "B", 1, 99, 5, -1, -1),
        (500_000_000, ADD, "S", 2, 101, 5, -1, -1),
        (1_500_000_000, ADD, "B", 3, 101, 2, -1, -1),
        (1_500_000_000, TRADE, "S", 2, 0, 2, 100, 101),
        (1_500_000_000, TRADE, "B", 3, 0, 2, 100, 101),
    ]
    _write_store(tmp_path, packets, tape_rows)
    cfg.write_mm_toml()
    return cfg, packets, mk_tape(tape_rows)


def test_rust_build_parity(store_cfg):
    cfg, packets, tape = store_cfg
    _run_mm(cfg, ["build",
                  "--store", str(cfg.store), "--market", cfg.market,
                  "--date", DAY, "--symbol", SYM,
                  "--cache", str(cfg.cache_dir()),
                  "--config", str(cfg.mm_toml_path()),
                  "--spec", str(cfg.spec)])

    py_df, ft, mp = decisions.tables_from_packets(cfg, DAY, SYM, packets, tape)
    ru_df = decisions._apply_alpha_exprs(
        cfg, SYM, pl.read_parquet(decisions.decisions_path(cfg, SYM, DAY)))
    assert set(py_df.columns) == set(ru_df.columns)
    py_df, ru_df = py_df.select(sorted(py_df.columns)), ru_df.select(sorted(py_df.columns))
    assert py_df.height == ru_df.height
    for c in py_df.columns:
        a, b = py_df[c].to_numpy(), ru_df[c].to_numpy()
        if py_df[c].dtype in (pl.Float32, pl.Float64):
            nan_eq = np.array_equal(np.isnan(a.astype("float64")), np.isnan(b.astype("float64")))
            assert nan_eq and np.allclose(a, b, rtol=1e-9, atol=1e-9, equal_nan=True), c
        else:
            assert np.array_equal(a, b), c

    f = pl.read_parquet(decisions.fills_path(cfg, SYM, DAY))
    assert np.array_equal(f["dec_ts"].to_numpy(), ft.dec_ts)
    for k, col in enumerate(("ahead_bid", "ahead_ask")):
        assert np.array_equal(np.asarray(f[col].to_list()), ft.ahead[:, k, :])
    for k, col in enumerate(("fill_tt_bid", "fill_tt_ask")):
        assert np.array_equal(np.asarray(f[col].to_list()), ft.fill_tt[:, k, :])
    for k, col in enumerate(("fill_l3_bid", "fill_l3_ask")):
        assert np.array_equal(np.asarray(f[col].to_list()), ft.fill_l3[:, k, :])
    m = pl.read_parquet(decisions.fills_meta_path(cfg, SYM, DAY))
    assert np.array_equal(np.asarray(m["offsets"].to_list()[0]), ft.offsets)
    assert int(m["passive_fills"][0]) == ft.passive_fills
    assert int(m["unknown_legs"][0]) == ft.unknown_legs
    mpf = pl.read_parquet(decisions.midpath_path(cfg, SYM, DAY))
    assert np.array_equal(mpf["ts"].to_numpy(), mp.ts)
    assert np.allclose(mpf["mid"].to_numpy(), mp.mid, equal_nan=True)
    assert np.array_equal(mpf["seg_end"].to_numpy(), mp.seg_end)


def test_rust_markout_parity(store_cfg, tmp_path):
    cfg, packets, tape = store_cfg
    _run_mm(cfg, ["build",
                  "--store", str(cfg.store), "--market", cfg.market,
                  "--date", DAY, "--symbol", SYM,
                  "--cache", str(cfg.cache_dir()),
                  "--config", str(cfg.mm_toml_path()),
                  "--spec", str(cfg.spec)])
    df, ft, mp = decisions.tables_from_packets(cfg, DAY, SYM, packets, tape)
    fv_arr = df["mid"].to_numpy() + 0.3  # non-trivial dev so offsets vary
    fv_path = tmp_path / "fv.parquet"
    pl.DataFrame({"dec_ts": df["dec_ts"], "fv_mid": fv_arr}).write_parquet(fv_path)
    out_path = tmp_path / "sums.parquet"
    _run_mm(cfg, ["markout",
                  "--cache", str(cfg.cache_dir()), "--date", DAY, "--symbol", SYM,
                  "--fv", str(fv_path), "--out", str(out_path),
                  "--deltas", "0.5,1.0", "--horizons", "0,1s",
                  "--models", "l3,tt", "--fee-ticks", "0.1",
                  "--dev-edges", "0,0.5,1,2"])
    ru = pl.read_parquet(out_path)

    ref_bid, ref_ask = df["ref_bid"].to_numpy(), df["ref_ask"].to_numpy()
    dev = np.abs(fv_arr / (cfg.tick(SYM)) - (ref_bid + ref_ask) / 2.0 / cfg.tick_scaled(SYM))
    frames = []
    for model in ("l3", "tt"):
        q = quote_markouts(ft, ref_bid, ref_ask, fv_arr, cfg.tick_scaled(SYM), mp,
                           [0.5, 1.0], ("0", "1s"), model=model)
        edges = np.unique(np.r_[np.array([0, 0.5, 1, 2.0]), np.inf])
        db = np.clip(np.digitize(np.abs(q["dev"].to_numpy()), edges[1:-1]), 0, 9)
        ah = q["ahead"].to_numpy().astype("float64")
        q = q.with_columns(
            pl.Series("dev_bucket", [f"d{b}" for b in db]),
            pl.Series("ahead_bucket", np.where(ah <= 0, "0", np.where(ah <= 5, "1-5",
                      np.where(ah <= 20, "6-20", np.where(ah <= 100, "21-100", ">100")))).astype(str)),
            pl.lit(model).alias("model"),
        )
        frames.append(q)
    py = day_sums(pl.concat(frames),
                  by=["model", "delta", "side", "dev_bucket", "ahead_bucket"],
                  fee_ticks=0.1)
    keys = ["fv", "model", "delta", "side", "dev_bucket", "ahead_bucket"]
    ru = ru.with_columns(pl.col("fv").str.strip_prefix("fv_"))
    j = py.with_columns(pl.lit("mid").alias("fv")).join(ru, on=keys, suffix="_ru", how="full")
    assert j.height == py.height == ru.height
    for c in py.columns:
        if c in keys:
            continue
        a = j[c].to_numpy().astype("float64")
        b = j[f"{c}_ru"].to_numpy().astype("float64")
        assert np.allclose(a, b, atol=1e-9, equal_nan=True), c
