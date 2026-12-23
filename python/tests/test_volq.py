"""Tests for qr_pipe.mm.volq — EWMA rate, sweep atlas, vol attach."""
import numpy as np
import polars as pl
import pytest
from types import SimpleNamespace

from qr_pipe.mm import volq

LN2 = np.log(2.0)
SEC = 1_000_000_000
P = 100_000  # tick in fixed-point


def test_lambda_hat_hand_values():
    ts = np.array([0, 10 * SEC, 20 * SEC])
    lam = volq.lambda_hat(ts, 30.0)
    k = LN2 / 30.0
    assert lam[0] == pytest.approx(k, abs=1e-15)
    want1 = k * np.exp(-10 * LN2 / 30) + k
    assert lam[1] == pytest.approx(want1, abs=1e-15)
    want2 = want1 * np.exp(-10 * LN2 / 30) + k
    assert lam[2] == pytest.approx(want2, abs=1e-15)
    # decay to a later time without a new trade adds nothing
    at = volq.lambda_at(ts, [25 * SEC], 30.0)
    assert at[0] == pytest.approx(want2 * np.exp(-5 * LN2 / 30), abs=1e-15)
    # before the first trade the rate is zero
    assert volq.lambda_at(ts, [-1], 30.0)[0] == 0.0


def _vol_file(tmp_path, rows):
    df = pl.DataFrame(
        {
            "symbol": ["X"] * len(rows),
            "known_at_ns": [r[0] for r in rows],
            "score": [r[1] for r in rows],
            "hi": [r[2] for r in rows],
            "width": [r[3] for r in rows],
        },
        schema={"symbol": pl.Utf8, "known_at_ns": pl.Int64,
                "score": pl.Float64, "hi": pl.Float64, "width": pl.Float64},
    )
    p = tmp_path / "vol.parquet"
    df.write_parquet(p)
    return p


def test_attach_vol_units(tmp_path):
    # one trade at t=0 -> lambda = ln2/30; score 1e6 bp^2/trade,
    # mid = 101 ticks -> sigma_tau = sqrt(1e6*L0*0.1*101^2*1e-8) = 0.4857
    vol = _vol_file(tmp_path, [(0, 1.0e6, 4.0e6, 2.0)])
    df = pl.DataFrame({"ts": [1], "mid": [101 * P]})
    out = volq.attach_vol(df, vol, np.array([0]), tick=P)
    row = out.row(0, named=True)
    L0 = LN2 / 30.0
    assert row["lambda"] == pytest.approx(L0, rel=1e-9)
    assert row["sigma_tau"] == pytest.approx(
        np.sqrt(1.0e6 * L0 * 0.1 * 101.0**2 * 1e-8), rel=1e-9)
    assert row["sigma_hi_tau"] == pytest.approx(
        np.sqrt(4.0e6 * L0 * 0.1 * 101.0**2 * 1e-8), rel=1e-9)
    assert row["width"] == 2.0


def _mini_store(tmp_path):
    """One synthetic day: raw_events + top_of_book for symbol X."""
    raw = tmp_path / "raw_events" / "market=futures" / "date=2025-10-21"
    tob = tmp_path / "top_of_book" / "market=futures" / "date=2025-10-21"
    raw.mkdir(parents=True)
    tob.mkdir(parents=True)
    legs = []
    oid_rest, oid_agg = 10, 20
    tid = 1
    ts = 0
    # sweep 1: SELL aggressor (oid 20) hits bids 100 and 99 (2 levels)
    for px, rest in ((100, 11), (99, 12)):
        legs += [
            dict(seq=len(legs), symbol="X", side="B", ts_ns=ts,
                 order_id=rest, action=2, price=0, volume=5,
                 trade_id=tid, trade_price=px * P, flags=0, system="t"),
            dict(seq=len(legs), symbol="X", side="S", ts_ns=ts,
                 order_id=oid_agg, action=2, price=0, volume=5,
                 trade_id=tid, trade_price=px * P, flags=0, system="t"),
        ]
        tid += 1
        ts += 1_000_000
    # event 2: single-level BUY aggressor (depth 1, denominator only)
    legs += [
        dict(seq=len(legs), symbol="X", side="S", ts_ns=ts,
             order_id=13, action=2, price=0, volume=3,
             trade_id=tid, trade_price=102 * P, flags=0, system="t"),
        dict(seq=len(legs), symbol="X", side="B", ts_ns=ts,
             order_id=21, action=2, price=0, volume=3,
             trade_id=tid, trade_price=102 * P, flags=0, system="t"),
        # a second trade at the same ts (another event, same packet):
        # unique-ts counting keeps it to 3 timestamps for 4 trade_ids
        dict(seq=len(legs), symbol="X", side="S", ts_ns=ts,
             order_id=14, action=2, price=0, volume=2,
             trade_id=tid + 1, trade_price=103 * P, flags=0, system="t"),
        dict(seq=len(legs), symbol="X", side="B", ts_ns=ts,
             order_id=22, action=2, price=0, volume=2,
             trade_id=tid + 1, trade_price=103 * P, flags=0, system="t"),
    ]
    pl.DataFrame(legs).with_columns(
        pl.col("ts_ns").cast(pl.Datetime("ns", "UTC")),
        pl.col("symbol").cast(pl.Categorical),
    ).write_parquet(raw / "part-0.parquet")
    tob_rows = [
        dict(symbol="X", ts_ns=t * SEC, bid_px=101 * P, ask_px=103 * P)
        for t in range(0, 10)
    ]
    pl.DataFrame(tob_rows).with_columns(
        pl.col("ts_ns").cast(pl.Datetime("ns", "UTC"))
    ).write_parquet(tob / "part-0.parquet")
    return SimpleNamespace(store=tmp_path)


def test_trade_ts_unique_events(tmp_path):
    cfg = _mini_store(tmp_path)
    ts = volq.trade_ts("2025-10-21", "X", "futures", cfg)
    assert len(ts) == 3  # 4 trade_ids, 3 distinct timestamps
    assert (np.diff(ts) > 0).all()


def test_sweeps_atlas(tmp_path):
    cfg = _mini_store(tmp_path)
    events, levels = volq.sweeps("2025-10-21", "X", "futures", cfg, tick=P)
    assert events.height == 3
    sweep = events.filter(pl.col("depth_levels") == 2).row(0, named=True)
    assert sweep["side"] == "S"
    assert sweep["volume"] == 10
    assert sweep["depth_levels"] == 2
    assert events["depth_levels"].to_list() == [2, 1, 1]
    # levels of the sweep: px 100P (k=1) and 99P (k=2); the depth-1
    # event contributes one level at 102P
    lv = levels.sort(["ev", "k"])
    assert lv["px_k"].to_list() == [100 * P, 99 * P, 102 * P, 103 * P]
    # markout at k=2 for a resting bid: mid(>=t)=102*P -> (102-99)=+3 ticks
    k2 = lv.filter((pl.col("k") == 2) & (pl.col("side") == "S")).row(0, named=True)
    assert k2["mo_100ms"] == pytest.approx(3.0)


def test_calibrate_omits_insignificant():
    rng = np.random.default_rng(0)
    n = 200
    fills = pl.DataFrame(
        {
            "ts": np.arange(n),
            "day": np.repeat(["d1", "d2"], n // 2),
            "hour": np.full(n, 10),
            "sigma_tau": np.exp(rng.normal(0, 1, n)),
            "sigma_hi_tau": np.exp(rng.normal(0.5, 0.5, n)),
            "sigma_hi_deep": np.exp(rng.normal(0.5, 0.5, n)),
            "width": np.ones(n),
            "entry_depth": (np.arange(n) % 2),
            "mo": rng.normal(0, 0.1, n),  # no vol dependence -> slope ~0
        }
    )
    out = volq.calibrate({"fills": fills}, pl.DataFrame(), {"skew_step": 20})
    assert "vol_l1_off" not in out and "vol_all_off" not in out
    assert "vol_l1" in out["_why"]
    assert out["vol_size_ref"] > 0
    assert out["vol_gamma"] > 0
    assert out["vol_risk_ticks"] > 0
