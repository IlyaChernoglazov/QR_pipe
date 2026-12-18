import numpy as np
import polars as pl
import pytest

from qr_pipe.mm import atlas as A


def test_tick_size():
    assert A.tick_size([1150000000, 1150050000, 1150200000, None]) == 50000
    assert A.tick_size([5, 5]) == 0


def test_eta():
    d = np.array([1, 1, -1, 1, 0, 1, -1])
    seg = np.zeros(7, int)
    c, a = A.eta_counts(d, seg)
    # pairs: (1,1) cont, (1,-1) alt, (-1,1) alt, (1,1) cont, (1,-1) alt
    assert c.sum() == 2 and a.sum() == 3
    assert A.eta(d, seg) == pytest.approx(2 / 6)
    seg2 = np.array([0, 0, 0, 1, 1, 1, 1])   # break between rows 2 and 3
    c2, a2 = A.eta_counts(d, seg2)
    assert c2.sum() + a2.sum() == 4


def test_spread_shares_sum():
    s = A.spread_shares([1, 1, 2, 3, 5, 0, np.nan])
    assert sum(s.values()) == pytest.approx(1.0)
    assert s["p1"] == pytest.approx(0.4)


def test_fee_family():
    fees = A.load_fees()
    assert A.fee_for("CRZ5", fees)["taker"] == pytest.approx(0.000044)
    assert A.fee_for("CNYRUB_TOM", fees)["taker"] == pytest.approx(0.000045)
    assert all(v["maker"] == 0 for v in fees.values())
    with pytest.raises(KeyError):
        A.fee_for("SiH6", fees)


def test_grid_stale_and_segments():
    ns = A.NS
    fr = pl.DataFrame({
        "t": np.array([0, 2, 100, 101, 103], dtype=np.int64) * ns + 1,
        "seg": [0, 0, 0, 1, 1], "sess": ["main"] * 5,
        **{c: [1.0, 2.0, 3.0, 4.0, 5.0] for c in A.GRID_COLS}})
    g = A.grid_1s(fr, stale_s=10)
    k = g["k"].to_list()
    # seg0 grid 1..100: points 13..100 stale (>10 s since t=2) dropped
    assert k[:12] == list(range(1, 13))
    assert 50 not in k
    assert g.filter(pl.col("seg") == 1)["k"].to_list() == [102, 103]
    v = A._lag_valid(g, 1)
    assert not v[0]
