"""Pure-function tests for qr_pipe.alpha.rub_flow (no store/qr needed)."""

import polars as pl
import pytest

from qr_pipe.alpha import rub_flow as rf


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setenv("QR_ALPHA_INSTRUMENTS",
                       "fx:CNYRUB_TOM,futures:CNYRUBF,futures:CR")
    monkeypatch.setenv("QR_MM_DATES", "2025-10-21,2025-10-22")


@pytest.fixture()
def cfg():
    return rf.RubFlowConfig()


def test_split_counts_31():
    s = rf.split_days([f"2026-04-{d:02d}" for d in range(1, 32)], (0.5, 0.25, 0.25))
    assert (len(s["dev"]), len(s["val"]), len(s["test"])) == (15, 8, 8)
    assert s["dev"][-1] < s["val"][0] < s["test"][0]


def test_split_small():
    s = rf.split_days(["2025-10-21", "2025-10-22"], (0.5, 0.25, 0.25))
    # round(2*0.25)=0 -> 2/0/0? round-half-even: round(0.5)=0
    assert sum(len(v) for v in s.values()) == 2
    assert s["test"] == [] or s["test"] == ["2025-10-22"]


def test_key_stability(cfg):
    days = ["2025-10-21", "2025-10-22"]
    assert rf.universe_key(cfg, days) == rf.universe_key(cfg, list(reversed(days)))
    cfg2 = rf.RubFlowConfig(instruments_text="fx:CNYRUB_TOM")
    assert rf.universe_key(cfg2, days) != rf.universe_key(cfg, days)


def test_parse_instruments_default():
    cfg = rf.RubFlowConfig(instruments_text=rf.DEFAULT_INSTRUMENTS)
    names = {i.name: i.market for i in cfg.instruments}
    assert names == {"CNYRUB_TOM": "fx", "CNY000000TOD": "fx", "CNYRUBF": "futures",
                     "CR": "futures", "Si": "futures", "USDRUBF": "futures"}


def test_front_symbol_family(cfg, tmp_path, monkeypatch):
    """Family resolution picks the most-traded matching symbol."""
    idx = pl.DataFrame({"symbol": ["CRZ5", "CRH6", "CNYRUBF"],
                        "msk_date": ["2025-10-21"] * 3,
                        "n_events": [1, 1, 1],
                        "n_trades": [100, 50, 999]})
    monkeypatch.setattr(rf.sample, "day_index", lambda c, d, names=(): idx)
    inst = [i for i in cfg.instruments if i.name == "CR"][0]
    assert rf.front_symbol(cfg, "2025-10-21", inst) == "CRZ5"


def test_notional_units(cfg):
    u = rf.RubFlowConfig(instruments_text=rf.DEFAULT_INSTRUMENTS).units()
    # TOM: 1 lot = 1 CNY, price RUB/CNY
    assert u["CNYRUB_TOM"]["qty_base"] == 1 and u["CNYRUB_TOM"]["price_div"] == 1
    # CNYRUBF: 1 lot = 1000 CNY
    assert u["CNYRUBF"]["qty_base"] == 1000
    # Si: RUB per 1000 USD; fees maker=0 / taker=0.0044% (user 2026-12-22)
    assert u["Si"]["price_div"] == 1000 and u["Si"]["taker"] == 0.000044
    assert u["USDRUBF"]["taker"] == 0.000044 and u["USDRUBF"]["maker"] == 0.0
    # notional_rub = qty * qty_base * px / price_div
    qty, px = 5, 11.5
    assert qty * u["CNYRUBF"]["qty_base"] * px / u["CNYRUBF"]["price_div"] == 57500.0


def test_add_notional_units():
    units = rf.RubFlowConfig(instruments_text=rf.DEFAULT_INSTRUMENTS).units()
    ev = pl.DataFrame({
        "date": ["2025-10-21"] * 4,
        "instrument": ["CNYRUB_TOM", "CR", "Si", "USDRUBF"],
        "qty": [100, 5, 3, 2],
        # vwap in RUB per price_div base units
        "vwap": [11.4, 11.65, 82980.0, 81.5],
    })
    usdcny = {"2025-10-21": 81.5 / 11.4}  # ~7.149 CNY per USD
    out = rf.add_notional(ev, units, usdcny).sort("instrument")
    r = {x["instrument"]: x for x in out.iter_rows(named=True)}
    # TOM: 100 lots * 1 CNY * 11.4 RUB/CNY
    assert r["CNYRUB_TOM"]["notional_rub"] == pytest.approx(100 * 1 * 11.4)
    assert r["CNYRUB_TOM"]["notional_cny"] == 100
    # CR: 5 lots * 1000 CNY * 11.65
    assert r["CR"]["notional_rub"] == pytest.approx(5 * 1000 * 11.65)
    assert r["CR"]["notional_cny"] == 5000
    # Si: 3 lots * 1000 USD * 82980 RUB/1000USD; cny = 3000 USD * usdcny
    assert r["Si"]["notional_rub"] == pytest.approx(3 * 1000 * 82980.0 / 1000)
    assert r["Si"]["notional_cny"] == pytest.approx(3000 * usdcny["2025-10-21"])
    # USDRUBF: 2 * 1000 USD * 81.5
    assert r["USDRUBF"]["notional_rub"] == pytest.approx(2 * 1000 * 81.5)
    assert r["USDRUBF"]["notional_cny"] == pytest.approx(2000 * usdcny["2025-10-21"])
    # missing day -> null cny for USD base, fine for CNY base
    ev2 = ev.with_columns(pl.lit("2025-10-22").alias("date"))
    out2 = rf.add_notional(ev2, units, {}).sort("instrument")
    r2 = {x["instrument"]: x for x in out2.iter_rows(named=True)}
    assert r2["Si"]["notional_cny"] is None
    assert r2["CNYRUB_TOM"]["notional_cny"] == 100


def test_table_verdict():
    df = pl.DataFrame({"verdict": ["PASS", "WARN", "PASS"]})
    assert rf._table_verdict(df) == "WARN"
    df = pl.DataFrame({"verdict": ["PASS", "FAIL"]})
    assert rf._table_verdict(df) == "FAIL"
    df = pl.DataFrame({"verdict": ["PASS"]})
    assert rf._table_verdict(df) == "PASS"


def test_check_fees_warns(cfg, monkeypatch, tmp_path):
    # with fees present everything passes
    cfg = rf.RubFlowConfig(instruments_text=rf.DEFAULT_INSTRUMENTS)
    t = rf.check_fees(cfg)
    v = {r["instrument"]: r["verdict"] for r in t.iter_rows(named=True)}
    assert all(x == "PASS" for x in v.values())
    # a toml missing fees for an instrument -> WARN
    p = tmp_path / "no_fees.toml"
    p.write_text("[X]\nmarket='fx'\nbase='CNY'\n", encoding="utf-8")
    monkeypatch.setenv("QR_ALPHA_TOML", str(p))
    cfg2 = rf.RubFlowConfig(instruments_text="fx:X")
    t2 = rf.check_fees(cfg2)
    assert t2["verdict"].to_list() == ["WARN"]


def test_load_universe_missing(cfg, monkeypatch, tmp_path):
    monkeypatch.setenv("QR_ALPHA_OUT", str(tmp_path))
    cfg = rf.RubFlowConfig()
    with pytest.raises(FileNotFoundError, match="00_data_check"):
        rf.load_universe(cfg)


def test_quick_book_check_verdict(tmp_path, monkeypatch):
    """book-only quality: crossed books fail, clean books pass."""
    from qr_pipe.mm import checks

    day = "2026-04-13"
    d = tmp_path / "top_of_book" / "market=futures" / f"date={day}"
    d.mkdir(parents=True)
    pl.DataFrame({
        "symbol": ["GOOD", "GOOD", "BAD", "BAD"],
        "ts_ns": [1, 2, 1, 2],
        "tradable": [True, True, True, True],
        "phase": ["tradable"] * 4,
        "bid_px": [1000, 1000, 2000, 2000],
        "ask_px": [1001, 1001, 1500, 1500],  # BAD is crossed (bid > ask)
        "crossed": [False, False, True, True],
    }).write_parquet(d / "part-0.parquet")

    from qr_pipe.mm import sample as _sample
    monkeypatch.setattr(_sample, "day_index",
                        lambda c, dd, names=(): pl.DataFrame(
                            {"symbol": ["GOOD", "BAD"], "msk_date": [day, day],
                             "n_events": [5, 5], "n_trades": [3, 3]}))

    class FakeCfg:
        market = "futures"
        symbols = ["GOOD", "BAD"]
        min_trades = 1
        store = tmp_path
        def tick_scaled(self, symbol):
            return 1

    out = checks.quick_book_check(FakeCfg(), [day])
    r = {row["symbol"]: row for row in out.iter_rows(named=True)}
    assert r["GOOD"]["pass"] is True
    assert r["BAD"]["pass"] is False
    assert "bad_book" in r["BAD"]["reason"]
