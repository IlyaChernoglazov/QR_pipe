"""Tests for mm.vol per-instrument horizon: n_trades_map, cb_feature_cols."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from qr_pipe.mm import vol as V

NS = V.NS_PER_S


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in ("QR_VOL_N_TRADES", "QR_VOL_N_SEC", "QR_VOL_MAX_ZERO"):
        monkeypatch.delenv(k, raising=False)


def _tr(n_trades, rate_per_s=1.0, zero_run=0, seed=0):
    """Synthetic trades frame (ts/seg/pkt/mid/r/vol/side as feature_rows
    expects) at a constant intensity; the first ``zero_run`` returns are
    exactly 0 (a coarse-tick flat stretch)."""
    rng = np.random.default_rng(seed)
    ts = (np.arange(n_trades) / rate_per_s * NS).astype(np.int64)
    r = rng.standard_normal(n_trades) * 0.5
    r[0] = np.nan                                # no previous mid
    if zero_run:
        r[1:1 + zero_run] = 0.0
    mid = 100.0 * np.exp(np.cumsum(np.nan_to_num(r) / 1e4))
    return pl.DataFrame({"ts": ts,
                         "seg": np.zeros(n_trades, np.int64),
                         "pkt": np.arange(n_trades, dtype=np.int64),
                         "mid": mid, "r": r,
                         "vol": np.ones(n_trades),
                         "side": np.ones(n_trades, np.int8)})


def _patch_days(monkeypatch, frames):
    """frames: {date: trades frame}; V.day_frames serves them."""
    monkeypatch.setattr(
        V, "day_frames",
        lambda cfg, day, symbol, **kw: (frames[day], {}))


# ---------------------------------------------------------------- N map

def test_n_scales_with_intensity(monkeypatch):
    frames = {"d1": _tr(2000, rate_per_s=2.0),
              "d2": _tr(2000, rate_per_s=0.5)}
    _patch_days(monkeypatch, frames)
    recs = [("FAST", "fx", "S1", "d1", None),
            ("SLOW", "fx", "S2", "d2", None)]
    m = V.n_trades_map(None, recs, ["FAST", "SLOW"], target_s=100,
                       verbose=False)
    # lambda = 2/s and 0.5/s exactly -> N ~ lambda * target_s
    assert m["FAST"] == 200
    assert m["SLOW"] == 50


def test_zero_run_grows_n(monkeypatch):
    # 300 flat trades out of 2000 at 1/s: windows shorter than ~300
    # trades still contain all-zero stretches -> N must grow past N0=100.
    frames = {"d1": _tr(2000, rate_per_s=1.0, zero_run=300)}
    _patch_days(monkeypatch, frames)
    recs = [dict(inst="CR", market="futures", symbol="CRZ5",
                 date="d1", prev_date=None)]
    m = V.n_trades_map(None, recs, ["CR"], target_s=100,
                       max_zero=0.01, verbose=False)
    assert m["CR"] > 100
    # and the chosen N actually satisfies the zero-share bound
    z = float((V.feature_rows(frames["d1"], m["CR"])["rv"]
               .to_numpy() == 0).mean())
    assert z <= 0.01


def test_env_override_is_uniform(monkeypatch):
    monkeypatch.setenv("QR_VOL_N_TRADES", "7")

    def _boom(*a, **k):
        raise AssertionError("day_frames must not be called")

    monkeypatch.setattr(V, "day_frames", _boom)
    m = V.n_trades_map(None, [], ["A", "B"], verbose=False)
    assert m == {"A": 7, "B": 7}


def test_empty_frames_fall_back(monkeypatch):
    empty = pl.DataFrame(schema={
        "ts": pl.Int64, "seg": pl.Int64, "pkt": pl.Int64,
        "mid": pl.Float64, "r": pl.Float64, "vol": pl.Float64,
        "side": pl.Int8})
    _patch_days(monkeypatch, {"d1": empty})
    recs = [("A", "fx", "S", "d1", None)]
    m = V.n_trades_map(None, recs, verbose=False)
    assert m == {"A": max(5, V.N_TRADES)}


def test_unsatisfiable_keeps_largest_and_warns(monkeypatch, capsys):
    # all returns zero -> z stays 1.0 at every N; keep the last rung.
    tr = _tr(1000, rate_per_s=1.0)
    tr = tr.with_columns(pl.Series("r", np.r_[np.nan,
                                              np.zeros(tr.height - 1)]))
    _patch_days(monkeypatch, {"d1": tr})
    m = V.n_trades_map(None, [("Z", "fx", "S", "d1", None)],
                       target_s=100, max_zero=0.01, verbose=True)
    n0 = 100                                   # lam=1/s x target_s
    assert m["Z"] == int(round(n0 * V._N_GROW[-1]))
    assert "WARNING" in capsys.readouterr().out


def test_cb_feature_cols():
    assert V.cb_feature_cols(50) == V.CB_FEATURES
    cols = V.cb_feature_cols(20)
    assert {"logrv_20", "logrv_40", "logrv_80"} <= set(cols)
    rest = [c for c in V.CB_FEATURES if not c.startswith("logrv_")]
    assert [c for c in cols if not c.startswith("logrv_")] == rest


def test_sample_recs_shapes():
    tuples = [("I1", "fx", "S1", "d1", "p1")]
    dicts = [{"inst": "I1", "symbol": "S1", "date": "d1",
              "prev_day": "p1", "keep": True},
             {"inst": "I1", "symbol": "S2", "date": "d2",
              "prev_date": "p2", "keep": False}]
    a = V._sample_recs(tuples)
    b = V._sample_recs(dicts)
    assert a == [{"inst": "I1", "market": "fx", "symbol": "S1",
                  "date": "d1", "prev": "p1"}]
    # keep=False row dropped, prev_day/prev_date both understood
    assert b == [{"inst": "I1", "market": None, "symbol": "S1",
                  "date": "d1", "prev": "p1"}]
