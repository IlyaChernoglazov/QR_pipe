import math

import numpy as np
import polars as pl
import pytest

from qr_pipe import arb

P = arb.PRICE_SCALE


def book(rows):
    """rows: (ts_ns, bid, ask) with prices in quote units (None = empty side)."""
    df = pl.DataFrame(
        {
            "ts_ns": [r[0] for r in rows],
            "bid_px": [None if r[1] is None else round(r[1] * P) for r in rows],
            "ask_px": [None if r[2] is None else round(r[2] * P) for r in rows],
        },
        schema={"ts_ns": pl.Int64, "bid_px": pl.Int64, "ask_px": pl.Int64},
    )
    return df.with_columns(
        two_sided=pl.col("bid_px").is_not_null() & pl.col("ask_px").is_not_null()
    ).with_columns(
        valid=pl.col("two_sided") & (pl.col("bid_px") < pl.col("ask_px")),
        mid=(pl.col("bid_px") + pl.col("ask_px")) / (2 * P),
        spread=(pl.col("ask_px") - pl.col("bid_px")) / P,
    )


def test_msk_ns():
    assert arb.msk_ns("2025-01-06", "10:00:00") == 1736146800 * 10**9
    assert arb.msk_ns("2025-01-06", "10:00:00.5") - arb.msk_ns("2025-01-06", "10:00:00") == 5 * 10**8


def test_twap_exact_holds_last_valid_mid():
    b = book([(0, 100, 102), (10, 103, 103), (20, 104, 106), (40, None, 106)])
    # crossed/locked row at 10 and one-sided row at 40 keep the previous valid mid
    twap, covered = arb.twap_exact(b, 5, 50)
    assert covered == 45
    assert twap == pytest.approx((101 * 15 + 105 * 30) / 45, abs=1e-12)
    assert math.isnan(arb.twap_exact(b, -10, 0)[0])


def test_asof_strict_and_rules():
    b = book([(0, 100, 102), (10, 103, 103)])
    assert np.isnan(arb.asof(b, [0])[0])
    assert arb.asof(b, [0], strict=False)[0] == 101
    assert arb.asof(b, [11])[0] == 101  # locked book is not valid
    assert arb.asof(b, [11], rule="two_sided")[0] == 103


def test_spread_and_rolling_dev():
    legs = [arb.Leg("A", "fx", 1.0, role="lead"), arb.Leg("B", "futures", -1.0, price_mult=0.5)]
    basket = arb.Basket(legs, size=1)
    assert arb.spread(basket, {"A": 10.0, "B": 18.0}) == pytest.approx(1.0)
    log = arb.Basket(legs, size=1, transform="log", offset=0.1)
    assert arb.spread(log, {"A": 10.0, "B": 18.0}) == pytest.approx(0.1 + math.log(10) - math.log(9))
    data = {"A": book([(0, 9, 11), (30, 11, 13)]), "B": book([(0, 17, 19)])}
    dev = arb.rolling_dev(basket, data, [20, 40, 50], window_ns=20)
    # S = 1 on [0,30), 3 afterwards; at t=40: avg over [20,40) = (1*10 + 3*10)/20 = 2
    assert dev["S"].to_list()[1:] == [3.0, 3.0]
    assert dev["avg"].to_list() == pytest.approx([1.0, 2.0, 3.0])
    assert dev["dev"].to_list() == pytest.approx([0.0, 1.0, 0.0])


def test_config_builder():
    legs = [
        arb.Leg("F", "futures", 1.0, role="lead", style="passive", lot=1000, clip=2),
        arb.Leg("S", "fx", -1.0, qty_step=1000, max_position=10_000),
        arb.Leg("G", "futures", -1.0, currency="USD", max_position=5),
    ]
    b = arb.Basket(legs, size=10, rate_symbols={"R": "futures"}, fx_rates={"USD": {"symbol": "R"}})
    c = b.config(store="s", start="d", end="d", calendar="c", section_map="m", mode={"mode": "once"})
    assert c["market"] == "futures" and c["symbol_markets"] == {"S": "fx"}
    assert c["symbol_max_position"] == {"F": 10, "S": 10_000, "G": 5, "R": 1}
    assert c["symbol_max_order_qty"]["F"] == 2 and c["symbol_currency"] == {"G": "USD"}
    assert c["params"]["legs"][0] == {"symbol": "F", "coef": 1.0, "price_mult": 1.0,
                                      "role": "lead", "style": "passive", "clip": 2}
    with pytest.raises(ValueError):
        arb.Basket([arb.Leg("F", "futures", 1.0)], size=1)
    with pytest.raises(ValueError):
        arb.Basket([legs[0], arb.Leg("X", "fx", -1.0)], size=1).config(
            store="s", start="d", end="d", calendar="c", section_map="m", mode={})
