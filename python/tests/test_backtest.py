"""pair_config / metrics helpers for the pair_twap backtest notebook."""
import json

import polars as pl
import pytest

from qr_pipe import backtest as bt


def test_pair_config_shape_and_modes():
    c = bt.pair_config("2025-10-20", "2025-10-31", quote="both", prior="d_implied")
    assert c["strategy"] == "pair_twap"
    assert c["start"] == "2025-10-20" and c["end"] == "2025-10-31"
    assert c["symbols"] == ["CNYRUBF", "CNYRUB_TOM"]
    assert c["symbol_markets"] == {"CNYRUB_TOM": "fx"}
    p = c["params"]
    assert p["size"] == 100_000
    assert p["edge"] == pytest.approx(0.003)
    assert p["unwind_at_end"] is False  # carry default
    assert "max_exposure" not in p  # unlimited by default
    assert p["prior"] == "d_implied"
    assert p["hedge"] == "market"
    assert "quote" not in p["legs"][0] and "quote" not in p["legs"][1]

    f = bt.pair_config("2025-10-20", "2025-10-31", quote="F")["params"]["legs"]
    assert f[1]["quote"] is False and "quote" not in f[0]
    t = bt.pair_config("2025-10-20", "2025-10-31", quote="TOM")["params"]["legs"]
    assert t[0]["quote"] is False and "quote" not in t[1]

    # tom_roll default "swap": TOM carry file + swap commission
    assert c["funding"]["CNYRUB_TOM"].endswith("CNYRUB_TOM_carry.json")
    assert c["funding_fee_bps"] == {"CNYRUB_TOM": 0.06}
    nr = bt.pair_config("2025-10-20", "2025-10-31", tom_roll="none")
    assert "CNYRUB_TOM" not in nr["funding"] and "funding_fee_bps" not in nr

    capped = bt.pair_config("2025-10-20", "2025-10-31", max_exposure_lots=1000)["params"]
    assert capped["max_exposure"] == 1_000_000
    flat = bt.pair_config("2025-10-20", "2025-10-31", carry=False)["params"]
    assert flat["unwind_at_end"] is True
    # extra strategy params pass through
    extra = bt.pair_config("2025-10-20", "2025-10-31", cooldown_ns=5)["params"]
    assert extra["cooldown_ns"] == 5
    with pytest.raises(ValueError):
        bt.pair_config("2025-10-20", "2025-10-31", quote="X")
    with pytest.raises(ValueError):
        bt.pair_config("2025-10-20", "2025-10-31", prior="bogus")


def _tiny_run(tmp_path):
    """Synthetic run dir: one trading day, one quote fill + one hedge fill."""
    import datetime as dt

    d = tmp_path / "run"
    d.mkdir()
    msk = 3 * 3600_000_000_000
    day0 = dt.datetime(2025, 10, 20).timestamp() * 1e9

    def ns(hours=0, minutes=0, seconds=0):
        return int(day0 + (hours * 3600 + minutes * 60 + seconds) * 1e9)

    # fills: id=1 quote buy F (maker), id=2 hedge sell TOM (taker),
    # id=3 quote sell F (maker), id=4 quote buy F (maker) -> F pos +1000
    fills = pl.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "ts_ns": [ns(10, 5), ns(10, 5), ns(11, 0), ns(11, 30)],
            "symbol": ["CNYRUBF", "CNYRUB_TOM", "CNYRUBF", "CNYRUBF"],
            "side": ["B", "S", "S", "B"],
            "price": [11.0e8, 11.0e8, 11.1e8, 11.0e8],
            "qty": [1000, 1_000_000, 1000, 1000],
            "maker": [True, False, True, True],
            "fee": [50.0, 50.0, 50.0, 50.0],
            "notional": [110_000.0, 110_000.0, 111_000.0, 110_000.0],
        }
    )
    fills.write_parquet(d / "fills.parquet")
    orders = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "ts_ns": [ns(10, 4), ns(10, 5), ns(10, 55), ns(11, 25)],
            "symbol": ["CNYRUBF", "CNYRUB_TOM", "CNYRUBF", "CNYRUBF"],
            "side": ["B", "S", "S", "B"],
            "price": [11.0e8, None, 11.1e8, 11.0e8],
            "qty": [1000, 1_000_000, 1000, 1000],
            "remaining": [0, 0, 0, 0],
            "status": ["filled", "filled", "filled", "filled"],
            "reason": ["", "", "", ""],
        }
    )
    orders.write_parquet(d / "orders.parquet")
    # positions at mark 18:45: F cash -10.9M + 1e6 CNY @11 = 100k gross;
    # TOM +11M cash - 1e6 CNY @11 = 0; net = gross - fees (+0 funding yet)
    positions = pl.DataFrame(
        {
            "ts_ns": [ns(18, 45), ns(18, 45),
                      ns(24 + 18, 45), ns(24 + 18, 45)],
            "symbol": ["CNYRUBF", "CNYRUB_TOM", "CNYRUBF", "CNYRUB_TOM"],
            "position": [1000, -1_000_000, 1000, -1_000_000],
            "cash": [-10_900_000.0, 11_000_000.0,
                     -10_900_000.0, 11_000_000.0],
            "mid": [11.0, 11.0, 11.0, 11.0],
            "pnl_gross": [100_000.0, 0.0, 100_000.0, 0.0],
            "pnl_net": [99_850.0, -50.0, 99_800.0, -50.0],
            "fees": [150.0, 50.0, 150.0, 50.0],
            "funding": [0.0, 0.0, -50.0, 0.0],
        }
    )
    positions.write_parquet(d / "positions.parquet")
    slog = pl.DataFrame(
        {
            "ts_ns": [ns(10, 5), ns(10, 5)],
            "kind": ["hedge", "minute"],
            "key": ["CNYRUB_TOM", "twap"],
            "value": [1_000_000.0, 0.01],
            "text": ["id=2", ""],
        }
    )
    slog.write_parquet(d / "strategy_log.parquet")
    pl.DataFrame(
        {
            "ts_ns": [ns(18, 50)],
            "trading_day": ["2025-10-20"],
            "symbol": ["CNYRUBF"],
            "position": [1000],
            "swaprate": [0.005],
            "lot": [1000.0],
            "amount": [-50.0],
            "fee": [0.0],
        }
    ).write_parquet(d / "funding.parquet")
    (d / "summary.json").write_text(
        json.dumps(
            {
                "pnl_gross": 100_000.0,
                "fees": 200.0,
                "pnl_net": 99_750.0,
                "n_orders": 4,
            }
        )
    )
    return d


def test_metrics_on_synthetic_run(tmp_path):
    d = _tiny_run(tmp_path)
    m = bt.metrics({"x": d})
    row = m.row(0, named=True)
    assert row["run"] == "x"
    assert row["gross"] == 100_000.0
    assert row["fees"] == 200.0
    assert row["funding"] == -50.0
    assert row["funding_perp"] == -50.0
    assert row["funding_tom"] == 0.0
    assert row["net"] == 99_750.0
    assert row["net_engine_end"] == 99_750.0
    assert row["days"] == 2
    assert row["d_mean"] == pytest.approx(49_875.0)
    # attribution: trades capture = +100k (sell@11.1 vs mid 11) - 200 fees
    assert row["pnl_trades"] == pytest.approx(99_800.0)
    assert row["pnl_inventory"] == 0.0
    # volumes in mln CNY: quote maker 1e6 x3 = 3e6; hedge 1e6 TOM
    assert row["maker_vol_m"] == pytest.approx(3.0)
    assert row["hedge_vol_m"] == pytest.approx(1.0)
    assert row["crossed_vol_m"] == 0.0
    assert row["unwind_vol_m"] == 0.0
    assert row["orders"] == 4
    assert row["max_abs_pair_m"] == pytest.approx(1.0)
    assert row["last_pair_m"] == pytest.approx(1.0)
    # identity: trades + inventory + funding == net (few RUB tolerance)
    att = bt._daily_attribution(bt._load_tables(d), "18:45", None, None)
    assert att["resid"].abs().max() < 5.0
