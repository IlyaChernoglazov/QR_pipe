"""Episodes, trading blocks and statistics of the trap_unload strategy."""
import json

import numpy as np
import polars as pl
import pytest

from qr_pipe.alpha import trap_unload as tu

S = tu.SEC


def fills(rows):
    return pl.DataFrame([{"order_id": k, "ts_ns": int(t * S), "role": role, "side": side, "price": px, "qty": q,
                          "maker": maker, "trade_through": False, "notional": px * q, "fee": fee, "trade_id": k,
                          "depth_bp": 12.0 if role == "trap" else float("nan")}
                         for k, (t, role, side, px, q, maker, fee) in enumerate(rows)])


def test_episode_is_flat_to_flat_with_fees_times_and_shares():
    e = tu.episodes(fills([(0, "trap", "B", 100.0, 10, True, 0.0), (5, "unload", "S", 101.0, 4, True, 0.0),
                           (20, "unload", "S", 102.0, 5, False, 3.0), (90, "close", "S", 99.0, 1, False, 1.0)]), lot=10)
    r = e.row(0, named=True)
    assert e.height == 1 and r["side"] == 1 and r["opened"] == 10 and r["peak"] == 10
    assert r["net_rub"] == pytest.approx((4 * 1 + 5 * 2 - 1) * 10 - 4.0)
    assert r["open_rub"] == pytest.approx(10_000) and r["net_bp"] == pytest.approx(r["net_rub"] / 10_000 * 1e4)
    assert (r["t_half"], r["t_90"], r["t_close"]) == (20.0, 20.0, 90.0)
    assert (r["by_unload"], r["by_taker"], r["by_trap"], r["by_force"]) == pytest.approx((0.4, 0.5, 0.0, 0.1))
    assert r["depth_bp"] == pytest.approx(12.0)


def test_opposite_trap_flips_the_position_into_a_new_episode():
    f = fills([(0, "trap", "B", 100.0, 10, True, 0.0), (1, "trap", "S", 103.0, 25, True, 0.0),
               (9, "unload", "B", 102.0, 15, True, 0.0)])
    e = tu.episodes(f)
    assert e["side"].to_list() == [1, -1] and e["opened"].to_list() == [10, 15]
    assert e["net_rub"].to_list() == pytest.approx([30.0, 15.0])
    assert e["by_trap"].to_list() == pytest.approx([1.0, 0.0])
    cash = (f["price"] * f["qty"] * (f["side"] == "S").cast(pl.Int8).replace_strict({0: -1, 1: 1})).sum()
    assert e["net_rub"].sum() == pytest.approx(cash)
    pos = pl.DataFrame({"ts_ns": [0, int(5 * S), int(20 * S)], "pnl_net": [0.0, 10.0, 45.0]})
    assert tu.add_excursion(e, pos)["mae_rub"].to_list() == pytest.approx([0.0, -20.0])


def test_open_position_at_the_end_is_an_error():
    with pytest.raises(RuntimeError):
        tu.episodes(fills([(0, "trap", "B", 100.0, 10, True, 0.0)]))


def test_trading_blocks_merge_day_sessions_and_split_at_clearing_and_night(tmp_path):
    ses = lambda *x: [{"session": n, "start": a, "end": b} for n, a, b in x]
    old = ses(("opening_auction", "08:50", "09:00"), ("morning", "09:00", "10:00"), ("main", "10:00", "18:50"),
              ("evening_clearing", "18:50", "19:05"), ("evening", "19:05", "23:50"))
    fx = ses(("main", "10:00", "19:00"), ("negotiated_and_OTC_CCP", "10:00", "23:50"))
    day = lambda f, x: {"sections": {"futures": {"trading": True, "sessions": f}, "fx": {"trading": True, "sessions": x}}}
    p = tmp_path / "cal.json"
    p.write_text(json.dumps({"days": {"2025-10-20": day(old, fx), "2025-10-21": day(old, fx)}}), encoding="utf-8")
    b = tu.trading_blocks(p, "futures", "2025-10-21")
    at = tu.msk_ns
    assert b == [[at("2025-10-20", "09:00"), at("2025-10-20", "18:50")], [at("2025-10-20", "19:05"), at("2025-10-20", "23:50")],
                 [at("2025-10-21", "09:00"), at("2025-10-21", "18:50")], [at("2025-10-21", "19:05"), at("2025-10-21", "23:50")]]
    assert tu.trading_blocks(p, "fx", "2025-10-21", "17:45", back=0) == [[at("2025-10-21", "10:00"), at("2025-10-21", "17:45")]]


def test_tx_stats_count_silent_seconds_as_zero():
    tx = pl.DataFrame({"date": ["d"] * 3, "second": [1, 1, 2], "kind": ["move", "new", "move"],
                       "role": ["trap", "unload", "unload"], "n": [40, 2, 8]})
    ep = pl.DataFrame({"t_close": [4.0]})
    r = tu.tx_stats(tx, 100.0, ep)
    assert r["tx_s"] == pytest.approx(0.5) and r["tx_max"] == 42 and r["sec_over_30"] == pytest.approx(0.01)
    assert r["moves_trap_s"] == pytest.approx(0.4) and r["moves_exit_s"] == pytest.approx(2.0)


def test_crossed_books_mark_the_day_bad():
    info = pl.DataFrame({"instrument": ["a", "a", "b", "b"], "date": ["d"] * 4,
                         "key": ["packets", "crossed"] * 2, "value": [1000.0, 0.0, 1000.0, 5.0]})
    r = tu.crossed_days(info).sort("instrument")
    assert r["bad"].to_list() == [False, True]


def test_load_table_concats_lv_with_missing_columns(tmp_path):
    """Runs differ in which `lv` keys appear (exit only exists in days with a
    position); the cached parquets must still concatenate."""
    days = pl.DataFrame({"instrument": ["a", "b"], "day": ["d", "d"]})
    variants = {"v": dict(depth_bp=10.0)}
    import hashlib
    h = "v-" + hashlib.sha256(json.dumps(variants["v"], sort_keys=True).encode()).hexdigest()[:8]
    for inst, t in (("a", pl.DataFrame({"ts_ns": [1, 2], "bid": [1.0, 1.1], "ask": [2.0, 2.1]})),
                    ("b", pl.DataFrame({"ts_ns": [1], "bid": [1.0], "exit": [1.5]}))):
        d = tmp_path / f"{inst}_d" / h
        d.mkdir(parents=True)
        t.write_parquet(d / "lv.parquet")
    t = tu.load_table(tmp_path, days, variants, "lv")
    assert t.height == 3 and t["exit"].null_count() == 2 and set(t["instrument"]) == {"a", "b"}


def test_pnl_stats_use_every_day():
    ep = pl.DataFrame({"date": ["d1", "d1", "d3"], "start": np.array([0, 10, 20]) * 3600 * S, "net_rub": [1000.0, -400.0, 3000.0],
                       "open_rub": [1e6] * 3, "mae_rub": [0.0, -500.0, 0.0]})
    r = tu.pnl_stats(ep, ["d1", "d2", "d3"])
    assert r["krub_day"] == pytest.approx(1.2) and r["wbp"] == pytest.approx(12.0) and r["worst_mae"] == pytest.approx(-0.5)
