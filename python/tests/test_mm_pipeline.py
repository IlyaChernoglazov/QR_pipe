"""Pipeline tests: no-lookahead, fair-value input hygiene, incremental fit,
quick_check gates — all on synthetic data."""
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from conftest import MM_TICK, mk_tape, px
from qr_pipe.mm import checks, decisions
from qr_pipe.mm.alphas import CONDITIONING_NAMES, DIRECTIONAL_NAMES, SOURCE_COLUMNS
from qr_pipe.mm.config import MMConfig
from qr_pipe.mm.fairvalue import LinearFV, MidFV, StoikovFV, WeightedMidFV, check_inputs
from qr_pipe.mm.tape import ADD, TRADE

S = 1_000_000_000


def mk_packets(n=10, mid0=100.0, step=1.0, start_s=1, phase="m"):
    """Synthetic packet frame with every column the alpha registry reads."""
    ts = (np.arange(n) + start_s) * S
    mid = mid0 + np.arange(n) * step
    cols = {
        "ts_ns": ts, "phase": np.array([phase] * n), "tradable": np.array([True] * n),
        "bid_px": ((mid - 1.0) * 1e8).astype(np.int64),
        "ask_px": ((mid + 1.0) * 1e8).astype(np.int64),
        "spread": np.full(n, 2 * MM_TICK, np.int64),
        "mid": mid, "microprice": ((mid + 0.1) * 1e8).astype(np.int64),
        "bid_qty": np.full(n, 10, np.int64), "ask_qty": np.full(n, 10, np.int64),
        "crossed": np.array([False] * n), "n_trades": np.full(n, 10, np.int64),
    }
    for c in SOURCE_COLUMNS:
        if c not in cols:
            cols[c] = np.full(n, 0.01, np.float64)
    return pl.DataFrame(cols)


def mk_cfg(tmp_path=None, **kw):
    kw.setdefault("decision_ms", 1000)
    kw.setdefault("latency_ms", 1)
    kw.setdefault("lifetime_ms", 1000)
    kw.setdefault("warmup_s", 0)
    kw.setdefault("horizons", ("0", "1s"))
    kw.setdefault("offsets", (-1, 0, 1))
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


def mk_small_tape():
    return mk_tape([
        (500, ADD, "B", 1, 99, 5, -1, -1),
        (500, ADD, "S", 2, 101, 5, -1, -1),
    ])


def test_no_lookahead_in_decision_features():
    cfg = mk_cfg()
    packets = mk_packets()
    tape = mk_small_tape()
    df1, _, _ = decisions.tables_from_packets(cfg, "d", "X", packets, tape)
    # perturb every column of packets strictly after ts = 5s
    cut = 5 * S
    pert = packets.with_columns(
        pl.when(pl.col("ts_ns") > cut).then(pl.lit(9999.0)).otherwise(pl.col(c)).alias(c)
        for c in packets.columns if c not in ("ts_ns", "phase", "tradable")
    )
    # keep the book valid under perturbation
    pert = pert.with_columns(
        pl.when(pl.col("ts_ns") > cut).then(pl.lit(9998.0 * 1e8).cast(pl.Int64)).otherwise(pl.col("bid_px")).alias("bid_px"),
        pl.when(pl.col("ts_ns") > cut).then(pl.lit(9999.0 * 1e8).cast(pl.Int64)).otherwise(pl.col("ask_px")).alias("ask_px"),
    )
    df2, _, _ = decisions.tables_from_packets(cfg, "d", "X", pert, tape)
    feat_cols = [c for c in df1.columns if not c.startswith("dm_")]
    early1 = df1.filter(pl.col("dec_ts") <= cut).select(feat_cols)
    early2 = df2.filter(pl.col("dec_ts") <= cut).select(feat_cols)
    assert early1.equals(early2), "features/ref prices changed under future perturbation"
    # targets legitimately use the future: dm_1s for dec <= 4s is still identical
    assert df1.filter(pl.col("dec_ts") <= cut - S)["dm_1s"].equals(
        df2.filter(pl.col("dec_ts") <= cut - S)["dm_1s"])


def test_fairvalue_inputs_never_fill_or_queue():
    bad = ("ahead", "fill", "join", "offset", "queue")
    fv_inputs = (
        MidFV().inputs
        + WeightedMidFV().inputs
        + StoikovFV("1s").inputs
        + LinearFV(["obi_l1", "ofi_1s"], h="1s").inputs
    )
    for c in fv_inputs:
        assert not any(b in c for b in bad), c
    with pytest.raises(ValueError):
        check_inputs(["mid", "fill_l3", "obi_l1"])
    with pytest.raises(ValueError):
        check_inputs(["ahead_bid"])


def test_linear_fv_accumulated_equals_direct():
    rng = np.random.default_rng(0)
    n = 200
    df = pl.DataFrame({
        "mid": 100.0 + rng.normal(0, 1, n).cumsum() * 0.01,
        "tick": np.full(n, MM_TICK, np.int64),
        "obi_l1": rng.uniform(-1, 1, n),
        "spread_ticks": rng.integers(1, 4, n).astype(float),
        "a": rng.normal(0, 1, n),
        "b": rng.normal(0, 1, n),
        "dm_1s": rng.normal(0, 0.5, n),
    })
    direct = LinearFV(["a", "b"], h="1s").fit(df)
    proto = LinearFV(["a", "b"], h="1s")
    proto.base = proto.base.fit(df)
    proto.fit_z(df)
    states = [proto.accumulate(df.slice(0, 100)), proto.accumulate(df.slice(100, 100))]
    incr = proto.fit_accumulated(states)
    assert np.allclose(direct.beta, incr.beta)
    assert np.allclose(direct.predict(df), incr.predict(df))
    # JSON round-trip
    from qr_pipe.mm.fairvalue import fv_from_dict
    back = fv_from_dict(direct.to_dict())
    assert np.allclose(back.predict(df), direct.predict(df))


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
