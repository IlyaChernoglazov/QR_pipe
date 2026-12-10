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


def test_asof_last():
    ts = np.array([10, 20, 30]); v = np.array([1.0, 2.0, 3.0])
    out = V.asof_last(ts, v, np.array([5, 10, 15, 35]))
    assert np.isnan(out[0])
    assert out[1:] == pytest.approx([1.0, 1.0, 3.0])


def test_mkt_var_series_causal():
    tr = _tr(400, rate_per_s=2.0)
    ts, h = V.mkt_var_series(tr)
    assert len(ts) == tr.height == len(h)
    assert np.isfinite(h).all()
    # spike in r at trade 200 must raise h only AFTER it (h[200] shifts
    # only via the whole-day burn-in variance -> rel ~1e-6)
    r = tr["r"].to_numpy().copy(); r[200] = 5.0
    ts2, h2 = V.mkt_var_series(tr.with_columns(pl.Series("r", r)))
    assert h2[200] == pytest.approx(h[200], rel=1e-4)
    assert h2[201] > h[201] * 5   # (1-lam)*r^2 = 0.06*25 dominates


def test_open_profile_boost_and_tail():
    rows = pl.DataFrame({"rv": np.r_[np.full(20, 4.0),
                                     np.full(300, 1.0)]})
    prof = V.open_profile([rows, rows.clone()], k=50)
    assert prof[:20] == pytest.approx(np.full(20, 4.0))
    assert prof[20] == pytest.approx(1.0)
    assert prof[-1] == 1.0
    # cap applies to crazy days
    hot = pl.DataFrame({"rv": np.r_[np.full(5, 1e4), np.full(300, 1.0)]})
    assert V.open_profile([hot], k=10)[0] == pytest.approx(5.0)


def test_min_since_open_feature():
    tr = _tr(300, rate_per_s=1.0)          # 1 trade/s -> row t seconds
    fr = V.feature_rows(tr, n=10)
    assert "min_since_open" in fr.columns
    mso = fr["min_since_open"].to_numpy()
    assert mso[0] == 0.0                        # first trade of the day
    assert mso[1] == pytest.approx(1 / 60.0)    # 1 trade/s -> +1s
    assert np.all(np.diff(mso) > 0)
    # second segment restarts the clock
    tr2 = tr.with_columns(pl.Series("seg", np.r_[np.zeros(150, np.int64),
                                                 np.ones(150, np.int64)]))
    fr2 = V.feature_rows(tr2, n=10)
    s2 = fr2.filter(pl.col("seg") == 1)["min_since_open"].to_numpy()
    assert s2.min() < 1.0


def test_fit_models_open_prof():
    r = np.random.default_rng(3).normal(0, 0.5, 400)
    rows = pl.DataFrame({
        "t": np.arange(300) * 10**9, "i": np.arange(300),
        "rv": np.full(300, 1.0)})
    d_tr = {"rows": rows, "r": r, "i": rows["i"].to_numpy()}
    d_te = {"rows": rows.clone(), "r": r.copy(),
            "i": rows["i"].to_numpy()}
    prof = np.full(50, 2.0)
    p0, _ = V.fit_models([d_tr], [d_te], n=20, n_starts=1,
                         warm=False, clip_q=None)
    p1, _ = V.fit_models([d_tr], [d_te], n=20, n_starts=1,
                         warm=False, clip_q=None, open_prof=prof)
    h0 = p0.loc[p0.model == "EWMA", "h"].to_numpy()
    h1 = p1.loc[p1.model == "EWMA", "h"].to_numpy()
    assert h1[:50] == pytest.approx(h0[:50] * 2.0)
    assert h1[60] == pytest.approx(h0[60])
