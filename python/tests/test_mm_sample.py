"""Tests for mm.sample: multi-instrument day keep/drop, prev session,
family front contract, day_index cache, ensure_features union,
session windows."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest

from qr_pipe.mm import data, sample as S, vol
from qr_pipe.mm.tape import TRADE
from test_mm_data import mk_cfg
from test_mm_vol import ts_msk


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("QR_MM_MARKET", "QR_MM_SYMBOLS", "QR_MM_DATES", "QR_START",
              "QR_END", "QR_VOL_INSTRUMENTS", "QR_VOL_MIN_TRADES",
              "QR_VOL_SESSIONS", "QR_STORE", "QR_MM_CACHE", "QR_CALENDAR"):
        monkeypatch.delenv(k, raising=False)


def _trades(sym, day, hh, n, tid0=1, vol=10):
    """n taker+maker trade legs at HH:MM MSK on ``day``."""
    rows = []
    for k in range(n):
        ts = ts_msk(day, hh, k % 60, k // 60)
        for side in ("B", "S"):
            rows.append((sym, ts, TRADE, side, 1000 + k, 7_500_000_000,
                         vol, tid0 + k, 7_500_000_000))
    return rows


def _adds(sym, day, hh, n):
    """n add/cancel (non-trade) events."""
    rows = []
    for k in range(n):
        rows.append((sym, ts_msk(day, hh, k % 60), k % 2, "B",
                     2000 + k, 7_500_000_000, 5, None, -1))
    return rows


def _write_raw(cfg, market, day, rows):
    d = (cfg.store / "raw_events" / f"market={market}" / f"date={day}")
    d.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: r[1])
    pl.DataFrame({
        "seq": np.arange(len(rows), dtype=np.uint64),
        "symbol": pl.Series([r[0] for r in rows], dtype=pl.String),
        "ts_ns": pl.Series([r[1] for r in rows], dtype=pl.Int64),
        "action": pl.Series([r[2] for r in rows], dtype=pl.Int32),
        "side": pl.Series([r[3] for r in rows], dtype=pl.String),
        "order_id": pl.Series([r[4] for r in rows], dtype=pl.UInt64),
        "price": pl.Series([r[5] for r in rows], dtype=pl.Int64),
        "volume": pl.Series([r[6] for r in rows], dtype=pl.Int64),
        "trade_id": pl.Series([r[7] for r in rows], dtype=pl.UInt64),
        "trade_price": pl.Series([r[8] for r in rows], dtype=pl.Int64),
    }).write_parquet(d / "part-0.parquet")


def test_weekend_partition_and_prev_evening(tmp_path):
    cfg = mk_cfg(tmp_path)
    fri, sat, mon = "2025-10-03", "2025-10-04", "2025-10-06"
    _write_raw(cfg, "futures", fri, _trades("CNYRUBF", fri, 12, 600))
    _write_raw(cfg, "futures", sat, _adds("CNYRUBF", sat, 12, 40))
    _write_raw(cfg, "futures", mon,
               _trades("CNYRUBF", fri, 20, 30)          # Fri evening leg
               + _trades("CNYRUBF", sat, 12, 10)         # Sat junk trades
               + _trades("CNYRUBF", mon, 10, 600, tid0=5000))

    smp = S.build_sample(instruments="futures:CNYRUBF",
                         dates=(fri, sat, mon), min_trades=100,
                         root=tmp_path)
    r = {x["date"]: x for x in smp.rows.iter_rows(named=True)}
    assert not r[sat]["keep"] and r[sat]["reason"] == "no_own_trades"
    assert r[mon]["keep"] and r[mon]["prev_date"] == fri
    assert r[mon]["n_trades_prev"] == 30 * 2          # taker+maker legs
    assert r[mon]["n_trades_outside"] == 10 * 2       # Sat junk dropped
    assert r[fri]["prev_date"] is None                # first partition
    # session mask keeps Friday evening inside Monday's file
    m = S.msk_date_mask(
        np.array([ts_msk(fri, 20), ts_msk(sat, 12), ts_msk(mon, 10)]),
        S.keep_dates(mon, r[mon]["prev_date"]))
    assert m.tolist() == [True, False, True]


def test_fx_tod_absent_one_day(tmp_path):
    cfg = mk_cfg(tmp_path)
    d1, d2, d3 = "2025-10-21", "2025-10-22", "2025-10-23"
    for d in (d1, d2, d3):
        rows = _trades("CNYRUB_TOM", d, 12, 600)
        if d != d2:
            rows += _trades("CNY000000TOD", d, 13, 600)
        _write_raw(cfg, "fx", d, rows)
    smp = S.build_sample(
        instruments="fx:CNYRUB_TOM,fx:CNY000000TOD",
        dates=(d1, d2, d3), min_trades=100, root=tmp_path, common=False)
    r = {(x["inst"], x["date"]): x
         for x in smp.rows.iter_rows(named=True)}
    assert not r[("CNY000000TOD", d2)]["keep"]
    assert r[("CNY000000TOD", d2)]["reason"] == "no_symbol"
    assert r[("CNYRUB_TOM", d2)]["keep"]
    assert smp.folds("CNY000000TOD") == [(d1, d3)]     # skips the gap day
    assert smp.folds("CNYRUB_TOM") == [(d1, d2), (d2, d3)]


def test_family_front_contract_roll(tmp_path):
    cfg = mk_cfg(tmp_path)
    d1, d2 = "2025-10-20", "2025-10-21"
    _write_raw(cfg, "futures", d1,
               _trades("CRZ5", d1, 12, 600) + _trades("CRH6", d1, 12, 100))
    _write_raw(cfg, "futures", d2,
               _trades("CRZ5", d2, 12, 100) + _trades("CRH6", d2, 12, 600))
    smp = S.build_sample(instruments="futures:CR", dates=(d1, d2),
                         min_trades=10, root=tmp_path)
    r = {x["date"]: x for x in smp.rows.iter_rows(named=True)}
    assert r[d1]["symbol"] == "CRZ5" and r[d2]["symbol"] == "CRH6"
    assert all(x["keep"] for x in r.values())


def test_below_min_trades_dropped(tmp_path):
    cfg = mk_cfg(tmp_path)
    d = "2025-10-21"
    _write_raw(cfg, "futures", d, _trades("CNYRUBF", d, 12, 100))
    smp = S.build_sample(instruments="futures:CNYRUBF", dates=(d,),
                         min_trades=500, root=tmp_path)
    row = smp.rows.row(0, named=True)
    assert not row["keep"] and row["reason"] == "n_trades<500"


def test_env_market_does_not_leak(tmp_path, monkeypatch):
    monkeypatch.setenv("QR_MM_MARKET", "fx")
    monkeypatch.setenv("QR_MM_SYMBOLS", "GARBAGE")
    cfg = mk_cfg(tmp_path)
    d = "2025-10-21"
    _write_raw(cfg, "futures", d, _trades("CNYRUBF", d, 12, 600))
    smp = S.build_sample(instruments="futures:CNYRUBF", dates=(d,),
                         min_trades=10, root=tmp_path)
    assert smp.cfg("futures").market == "futures"
    assert smp.cfg("futures").symbols == ("CNYRUBF",)
    assert smp.rows.row(0, named=True)["keep"]


def test_parse_instruments_errors():
    with pytest.raises(ValueError):
        S.parse_instruments("CNYRUBF")               # missing market:
    with pytest.raises(ValueError):
        S.parse_instruments("stock:SBER")            # unknown market
    with pytest.raises(ValueError):
        S.parse_instruments("fx:A,futures:A")        # duplicate key
    out = S.parse_instruments("fx:CNYRUB_TOM, futures:CR")
    assert [i.key for i in out] == ["CNYRUB_TOM", "CR"]
    assert S.matches("CR", "CRZ5") and S.matches("CR", "CRH6")
    assert not S.matches("CR", "CNYRUBF")
    assert S.matches("CNYRUB_TOM", "CNYRUB_TOM")


def test_day_index_cache_invalidation(tmp_path):
    cfg = mk_cfg(tmp_path)
    d = "2025-10-21"
    _write_raw(cfg, "futures", d, _trades("CNYRUBF", d, 12, 10))
    i1 = S.day_index(cfg, d, ("CNYRUBF",))
    assert i1["n_trades"].sum() == 20
    # same file rewritten with more rows -> size/mtime change -> rebuild
    _write_raw(cfg, "futures", d, _trades("CNYRUBF", d, 12, 30))
    i2 = S.day_index(cfg, d, ("CNYRUBF",))
    assert i2["n_trades"].sum() == 60
    # request for a new symbol appends to the same cache
    i3 = S.day_index(cfg, d, ("CNYRUBF", "SiH6"))
    assert set(i3["symbol"].unique()) == {"CNYRUBF"}  # SiH6 absent


def test_ensure_features_unions_existing(tmp_path, monkeypatch):
    cfg = mk_cfg(tmp_path, symbols=("XX",), min_trades=0)
    day = "2025-10-21"
    raw = cfg.store / "raw_events" / f"market={cfg.market}" / f"date={day}"
    raw.mkdir(parents=True)
    pl.DataFrame({"symbol": ["XX"]}).write_parquet(raw / "part-0.parquet")
    feat = (cfg.store / "features" / "bar=event"
            / f"market={cfg.market}" / f"date={day}")
    lab = (cfg.store / "labels" / "bar=event"
           / f"market={cfg.market}" / f"date={day}")
    feat.mkdir(parents=True)
    lab.mkdir(parents=True)
    pl.DataFrame({"symbol": ["YY"], "l3_x": [1.0],
                  "ideas_y": [1.0]}).write_parquet(feat / "part-0.parquet")
    pl.DataFrame({"symbol": ["YY"], data.LABEL_SENTINEL: [0.0]}
                 ).write_parquet(lab / "part-0.parquet")

    calls = []
    monkeypatch.setattr(
        data.subprocess, "run",
        lambda cmd, **kw: calls.append(cmd)
        or SimpleNamespace(returncode=0, stdout="", stderr=""))
    assert data.ensure_features(cfg, day)
    cmd = calls[0]
    assert cmd[cmd.index("--symbols") + 1] == "XX,YY"


# ------------------------------------------------------------- sessions

def _calendar(tmp_path, days):
    p = tmp_path / "cal.json"
    p.write_text(json.dumps({"days": days}))
    return p


def _fx_days(*days, start="10:00", end="19:00"):
    return {d: {"day_type": "workday", "sections": {
        "fx": {"trading": True, "sessions": [
            {"session": "main", "start": start, "end": end}]}}}
        for d in days}


def test_session_labels_pre_ets(tmp_path):
    cal = _calendar(tmp_path, _fx_days("2025-10-03", "2025-10-06"))
    ts = np.array([
        ts_msk("2025-10-03", 20, 0),   # prev evening -> "evening"
        ts_msk("2025-10-03", 12, 0),   # prev day session -> "" (outside)
        ts_msk("2025-10-06", 9, 30),   # own morning
        ts_msk("2025-10-06", 12, 0),   # own main
        ts_msk("2025-10-06", 19, 30),  # own evening (clock >= fx end)
        ts_msk("2025-10-05", 12, 0),   # other date -> ""
    ])
    lab = S.session_labels(ts, "2025-10-06", "2025-10-03", cal)
    assert lab.tolist() == ["evening", "", "morning", "main",
                            "evening", ""]


def test_fx_main_window_calendar_and_fallback(tmp_path):
    cal = _calendar(tmp_path, _fx_days("2026-09-14",
                                       start="09:00", end="19:00"))
    assert S.fx_main_window("2026-09-14", cal) == (540, 1140)
    assert S.fx_main_window("2020-01-01", cal) == (600, 1140)  # missing
    assert S.fx_main_window("2020-01-01",
                            tmp_path / "missing.json") == (600, 1140)


def test_active_sessions_and_mask(tmp_path, monkeypatch):
    monkeypatch.setenv("QR_VOL_SESSIONS", "main,evening")
    assert S.active_sessions() == ("main", "evening")
    monkeypatch.setenv("QR_VOL_SESSIONS", "nope")
    with pytest.raises(ValueError):
        S.active_sessions()
    monkeypatch.delenv("QR_VOL_SESSIONS")
    assert S.active_sessions() == ("main",)

    cal = _calendar(tmp_path, _fx_days("2025-10-06"))
    ts = np.array([ts_msk("2025-10-06", 12, 0),
                   ts_msk("2025-10-06", 9, 30),
                   ts_msk("2025-10-06", 21, 0)])
    m = S.session_mask(ts, "2025-10-06", None, sessions=("main",),
                       calendar_path=cal)
    assert m.tolist() == [True, False, False]
    mall = S.session_mask(ts, "2025-10-06", None, sessions=S.SESSIONS,
                          calendar_path=cal)
    assert mall.tolist() == [True, True, True]


def test_vol_params_sessions():
    assert vol.vol_params(sessions=("main",)) \
        != vol.vol_params(sessions=S.SESSIONS)


def test_load_trades_ts_filter(tmp_path):
    from qr_pipe.mm import measure as M
    cfg = mk_cfg(tmp_path)
    day = "2025-10-21"
    _write_raw(cfg, "fx", day,
               _trades("CNYRUB_TOM", day, 12, 4)
               + _trades("CNYRUB_TOM", day, 21, 4, tid0=100))
    all_tr = M.load_trades(cfg.store, "fx", day, "CNYRUB_TOM")
    assert all_tr.height == 8
    main = M.load_trades(
        cfg.store, "fx", day, "CNYRUB_TOM",
        ts_filter=lambda ts: ts < ts_msk("2025-10-21", 19, 0))
    assert main.height == 4


def test_dropped_partition_with_other_session_is_warned(tmp_path, capsys):
    cfg = mk_cfg(tmp_path)
    fri, sat, mon = "2025-10-03", "2025-10-04", "2025-10-06"
    _write_raw(cfg, "futures", fri, _trades("CRZ5", fri, 12, 600))
    # Saturday file holds ONLY Friday-evening trades of the contract
    _write_raw(cfg, "futures", sat, _trades("CRZ5", fri, 20, 30))
    _write_raw(cfg, "futures", mon,
               _trades("CRH6", mon, 10, 600, tid0=5000)
               + _trades("CRZ5", mon, 11, 100, tid0=9000))
    smp = S.build_sample(instruments="futures:CR", dates=(fri, sat, mon),
                         min_trades=100, root=tmp_path)
    r = {x["date"]: x for x in smp.rows.iter_rows(named=True)}
    assert r[sat]["symbol"] == "CRZ5"
    assert not r[sat]["keep"] and r[sat]["reason"] == "no_own_trades"
    assert r[sat]["n_trades_prev"] + r[sat]["n_trades_outside"] == 30 * 2
    assert r[mon]["symbol"] == "CRH6"
    smp.report()
    out = capsys.readouterr().out
    assert "dropped partitions carrying trades" in out
    assert "Contract rolls for CR" in out and f"{mon}->CRH6" in out


def test_common_days_across_markets(tmp_path):
    cfg = mk_cfg(tmp_path)
    d1, d2, sat, d3 = "2025-10-02", "2025-10-03", "2025-10-04", "2025-10-06"
    for d in (d1, d2, d3):                       # fx: no weekend partition
        rows = _trades("CNYRUB_TOM", d, 12, 600)
        if d != d2:                              # TOD holiday on d2
            rows += _trades("CNY000000TOD", d, 13, 600)
        _write_raw(cfg, "fx", d, rows)
    for d in (d1, d2, sat, d3):                  # futures trade on Sat too
        _write_raw(cfg, "futures", d, _trades("CNYRUBF", d, 12, 600))
    smp = S.build_sample(
        instruments="fx:CNYRUB_TOM,fx:CNY000000TOD,futures:CNYRUBF",
        dates=(d1, d2, sat, d3), min_trades=100, root=tmp_path)
    r = {(x["inst"], x["date"]): x for x in smp.rows.iter_rows(named=True)}
    for inst in smp.inst_keys:
        assert smp.days(inst) == [d1, d3]
        assert smp.folds(inst) == [(d1, d3)]
    assert r[("CNY000000TOD", d2)]["reason"] == "no_symbol"
    assert r[("CNYRUB_TOM", d2)]["reason"] == "not_common(CNY000000TOD)"
    assert r[("CNYRUBF", d2)]["reason"] == "not_common(CNY000000TOD)"
    assert r[("CNYRUBF", sat)]["reason"] ==         "not_common(CNYRUB_TOM,CNY000000TOD)"
    # session logic stays per instrument: prev of d3 for futures is Sat
    assert r[("CNYRUBF", d3)]["prev_date"] == sat
    assert r[("CNYRUB_TOM", d3)]["prev_date"] == d2
