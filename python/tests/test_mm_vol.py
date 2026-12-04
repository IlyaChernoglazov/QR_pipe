"""Synthetic tests for mm.vol (session mask, targets, entropy, models)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

from qr_pipe.mm import vol

NS = vol.NS_PER_S
MSK = vol.MSK_OFFSET_NS
DAY = vol.DAY_NS


def ts_msk(day: str, hh: int, mm: int = 0, ss: int = 0) -> int:
    """ns timestamp for HH:MM:SS MSK on a calendar date."""
    base = (pd.Timestamp(day) - pd.Timedelta(hours=3)).value
    return base + (hh * 3600 + mm * 60 + ss) * NS


# ------------------------------------------------------------ session mask

def test_session_mask_evening_and_weekend():
    # file of Monday 2025-01-13 holds Friday 19:00-23:50 + Monday until 18:50
    ts = np.array([
        ts_msk("2025-01-10", 19, 30),   # Friday evening session -> keep (prev)
        ts_msk("2025-01-11", 12, 0),    # Saturday session -> drop
        ts_msk("2025-01-12", 12, 0),    # Sunday session -> drop
        ts_msk("2025-01-13", 10, 0),    # Monday day session -> keep
        ts_msk("2025-01-13", 23, 0),    # Monday evening -> keep
    ])
    m = vol.session_mask(ts, "2025-01-13", "2025-01-10")
    assert m.tolist() == [True, False, False, True, True]


def test_session_mask_first_day_no_prev():
    ts = np.array([ts_msk("2025-01-02", 20, 0), ts_msk("2025-01-03", 10, 0)])
    m = vol.session_mask(ts, "2025-01-03", None)
    assert m.tolist() == [False, True]


# ------------------------------------------------------------------ targets

def _tr(n_trades=300, n2=100, seed=1, pkt_every=1):
    """Trade frame with pkt_every trades per packet, one gap split."""
    rng = np.random.default_rng(seed)
    k = n_trades + n2
    seg = np.r_[np.zeros(n_trades, np.int64), np.ones(n2, np.int64)]
    ts = np.arange(k, dtype=np.int64) * NS
    ts[n_trades:] += 3600 * NS
    pkt = np.arange(k, dtype=np.int64) // pkt_every + seg * 10 ** 6
    mid = 100 + np.cumsum(rng.standard_normal(k) * 0.01)
    r = np.full(k, np.nan)
    ok = np.diff(seg, prepend=-1) == 0
    r[1:][ok[1:]] = 1e4 * np.diff(np.log(mid))[ok[1:]]
    return pl.DataFrame({"ts": ts, "seg": seg, "pkt": pkt, "mid": mid,
                         "r": r, "vol": np.ones(k),
                         "side": np.ones(k, np.int8)})


def test_feature_rows_rv_and_decision_grid():
    tr = _tr(300, 100, pkt_every=1)
    d = vol.feature_rows(tr, None, n=50)
    # decision rows = last trade of each packet = every trade here
    assert d.height == 300
    r = tr["r"].to_numpy()
    i0 = int(d["i"][0])
    assert np.isclose(d["rv"][0], np.nansum(r[i0 + 1:i0 + 51] ** 2))
    assert np.isclose(d["r_h"][0], np.nansum(r[i0 + 1:i0 + 51]))
    assert np.isclose(d["dur_s"][0], (tr["ts"][i0 + 50] - tr["ts"][i0]) / NS)
    # rows near segment ends are dropped (window would cross the gap)
    assert ((d["i"] < 300) == (d["i"] + 50 < 300)).all()


def test_feature_rows_packet_last_trade_only():
    tr = _tr(120, 0, pkt_every=3)
    d = vol.feature_rows(tr, None, n=50)
    # one decision per packet: dec indices are 2,5,8,...
    assert (d["i"] % 3 == 2).all()


def test_feature_rows_segment_crossing_dropped():
    tr = _tr(60, 60, pkt_every=1)
    d = vol.feature_rows(tr, None, n=50)
    # windows entirely in seg 0: i in [0, 9]; in seg 1: i in [60, 69]
    assert set(d["i"].to_list()) <= set(range(0, 10)) | set(range(60, 70))


def test_qlike_star_min_at_mean_and_finite_at_zero():
    rng = np.random.default_rng(0)
    y = rng.gamma(2.0, 5.0, 20000)
    hs = np.linspace(1, 30, 61)
    q = [vol.qlike_star(y, np.full(len(y), h)).mean() for h in hs]
    assert hs[int(np.argmin(q))] == pytest.approx(y.mean(), abs=hs[1] - hs[0])
    assert np.isfinite(vol.qlike_star(np.array([0.0]), np.array([3.0]))[0])


def test_qlike_star_equals_qlike_up_to_y_term():
    rng = np.random.default_rng(2)
    y = rng.gamma(2, 2, 500) + 0.5
    h1 = np.full(500, 5.0); h2 = np.full(500, 8.0)
    d1 = (vol.qlike_star(y, h1) - vol.qlike_star(y, h2))
    d2 = (vol.qlike(y, h1) - vol.qlike(y, h2))
    assert np.allclose(d1, d2)


def test_dm_identical_is_zero():
    l = np.random.default_rng(3).normal(size=50)
    assert vol.dm_stat(l, l) == 0.0


# ------------------------------------------------------------------- folds

def test_folds_disjoint_ordered():
    days = [f"2025-01-{d:02d}" for d in range(1, 31)]
    f = vol.folds(days, train=10, test=5)
    assert len(f) == 4
    for fo in f:
        assert max(fo["train"]) < min(fo["test"])
    # non-overlapping test blocks
    tests = [t for fo in f for t in fo["test"]]
    assert len(set(tests)) == len(tests)
    assert f[0]["test"] == days[10:15] and f[1]["test"] == days[15:20]
    assert f[3]["test"] == days[25:30]


# ------------------------------------------------------------------ EGARCH

def _egarch_sim(params, n, seed=0):
    w, b, a, g = params
    rng = np.random.default_rng(seed)
    e_abs = np.sqrt(2 / np.pi)
    lh = w / (1 - b)
    r = np.empty(n)
    for t in range(n):
        h = np.exp(lh)
        z = rng.standard_normal()
        r[t] = np.sqrt(h) * z
        lh = w + b * lh + a * (abs(z) - e_abs) + g * z
    return r


def test_egarch_forecast_matches_manual_recursion():
    p = {"omega": -0.1, "beta": 0.9, "alpha": 0.15, "gamma": -0.05}
    r = np.random.default_rng(4).normal(0, 3, 500)
    h = vol.egarch_forecast(p, [r])[0]
    lh = p["omega"] / (1 - p["beta"])
    e_abs = np.sqrt(2 / np.pi)
    for t in range(1, len(r), 37):
        # recompute lh at t manually
        lh_t = p["omega"] / (1 - p["beta"])
        for s in range(t):
            z = r[s] / np.exp(0.5 * lh_t)
            lh_t = (p["omega"] + p["beta"] * lh_t
                    + p["alpha"] * (abs(z) - e_abs) + p["gamma"] * z)
        assert np.isclose(h[t], np.exp(lh_t), rtol=1e-9)


def test_egarch_recovers_params():
    true = (-0.05, 0.95, 0.10, -0.05)
    r = _egarch_sim(true, 20000, seed=7)
    fit = vol.egarch_fit([r], n_starts=8, seed=1)
    assert fit["beta"] == pytest.approx(true[1], abs=0.05)
    assert fit["alpha"] == pytest.approx(true[2], abs=0.06)
    assert fit["gamma"] == pytest.approx(true[3], abs=0.05)
    assert fit["omega"] == pytest.approx(true[0], abs=0.05)


# ------------------------------------------------------------- Li features

def _li(d_max: int, ke, fb, fa, ts=None, seg=None, vb=None, va=None):
    n = len(ke)
    if vb is None:
        vb = fb
    if va is None:
        va = fa
    pad = lambda v: [np.pad(np.asarray(x, float), (0, d_max - len(x))).tolist()
                     for x in v]
    return pl.DataFrame({
        "ts": np.array(ts if ts is not None else np.arange(n) * NS, np.int64),
        "seg": np.array(seg if seg is not None else np.zeros(n), np.int64),
        "mid_ticks": np.full(n, 100.0), "dmid_ticks": np.zeros(n),
        "cov": np.full(n, d_max, np.int64),
        "ke": pad(ke), "fb": pad(fb), "fa": pad(fa), "vb": pad(vb), "va": pad(va),
    })


def test_li_packet_T_and_dS_hand_values():
    # d_max=2, delta=1, g=2: T = ke1 + 2*(fb1+fa1)
    li = _li(2, ke=[[3, 0], [1, 0], [4, 0]],
             fb=[[1, 0], [2, 0], [0, 0]], fa=[[1, 0], [0, 0], [1, 0]])
    T = vol.packet_T(li, 1, 2.0)
    assert np.allclose(T, [3 + 2 * 2, 1 + 2 * 2, 4 + 2 * 1])
    dS = vol.packet_dS(li, 1, 2.0)
    assert np.isnan(dS[0])
    assert np.isclose(dS[1], (5 - 7) / 5)
    assert np.isclose(dS[2], (6 - 5) / 6)


def test_li_dS_resets_and_skips_zero_T():
    li = _li(1, ke=[[0], [0], [5], [1]],
             fb=[[0], [0], [0], [0]], fa=[[0], [0], [0], [0]],
             seg=[0, 0, 1, 1])
    dS = vol.packet_dS(li, 1, 1.0)
    # T = [0,0,5,1]: first packet NaN, T=0 -> NaN, seg break -> NaN
    assert np.isnan(dS[0]) and np.isnan(dS[1]) and np.isnan(dS[2])
    assert np.isclose(dS[3], (1 - 5) / 1)


def test_fit_delta_volume_rule():
    # marks: mid differences alternate +0.1/-0.1 deterministically
    n = 60
    mid = 100 + np.arange(n) * 0.1 * np.tile([1.0, -1.0], n // 2)
    marks = pl.DataFrame({
        "ts": np.arange(n, dtype=np.int64) * NS,
        "seg": np.zeros(n, np.int64),
        "mid": mid, "r1": np.full(n, 0.1)})
    # AQV(d=1) moves opposite to mid (corr < 0 -> delta=1 wins)
    vb = [0.0 if i % 2 == 0 else 1.0 for i in range(n)]
    li = _li(3, ke=[[0]] * n, fb=[[0]] * n, fa=[[0]] * n,
             vb=[[v, 0, 0] for v in vb], va=[[0.0, 0.0, 0.0]] * n,
             ts=np.arange(n, dtype=np.int64) * NS)
    d, capped = vol.fit_delta([marks], [li], 3)
    assert d == 1 and not capped
    # volumes positively correlated with dm at every depth -> d_max + flag
    li2 = _li(2, ke=[[0]] * n, fb=[[0]] * n, fa=[[0]] * n,
              vb=[[1.0 - v, 0.0] for v in vb], va=[[0.0, 0.0]] * n,
              ts=np.arange(n, dtype=np.int64) * NS)
    d2, cap2 = vol.fit_delta([marks], [li2], 2)
    assert d2 == 2 and cap2


def test_fit_g_hand_value():
    # two packets per 60s window, fdiff moves by 2, KE sums 10 -> ratio 5
    li = _li(1, ke=[[4], [6]], fb=[[10], [11]], fa=[[1], [0]],
             ts=[0, 30 * NS])
    assert vol.fit_g([li], 1) == pytest.approx(10 / 2)


# ------------------------------------------------------- causality (marks)

def test_asof_in_seg_never_crosses():
    src_ts = np.array([1, 3, 5, 7]) * NS
    src_seg = np.array([0, 0, 1, 1])
    val = np.array([10., 20., 30., 40.])
    q_ts = np.array([2, 6]) * NS
    q_seg = np.array([0, 1])
    out = vol.asof_in_seg(src_ts, src_seg, val, q_ts, q_seg)
    assert np.isclose(out[0], 10.0)
    assert np.isclose(out[1], 30.0)  # last value of seg 1, not 20 of seg 0


def test_trade_entropy_causal_and_reset():
    rng = np.random.default_rng(3)
    n = 400
    ts = np.arange(n, dtype=np.int64) * 2 * NS
    seg = np.zeros(n, np.int64)
    mid = 100 + np.cumsum(rng.standard_normal(n) * 0.01)
    v = rng.integers(1, 9, n).astype(float)
    H = vol.trade_entropy(mid, v, ts, seg)
    cut = 200
    H2 = vol.trade_entropy(mid[:cut], v[:cut], ts[:cut], seg[:cut])
    m = np.isfinite(H2)
    assert np.allclose(H[:cut][m], H2[m])
    assert np.isnan(H[0])


def test_trade_entropy_resets_at_segment():
    rng = np.random.default_rng(4)
    n = 300
    ts = np.arange(n, dtype=np.int64) * 2 * NS
    seg = np.r_[np.zeros(150, np.int64), np.ones(150, np.int64)]
    mid = 100 + np.cumsum(rng.standard_normal(n) * 0.01)
    v = rng.integers(1, 9, n).astype(float)
    H = vol.trade_entropy(mid, v, ts, seg)
    first_seg1 = int(np.searchsorted(seg, 1))
    assert np.isnan(H[first_seg1])


def test_flat_share_bounds_and_reset():
    r = np.r_[np.zeros(60), np.ones(60), np.zeros(60)]
    seg = np.r_[np.zeros(120, np.int64), np.ones(60, np.int64)]
    fs = vol.flat_share(r, seg, w=120)
    assert fs[119] == pytest.approx(0.5)
    assert fs[130] == pytest.approx(1.0)


def test_fit_models_shapes_and_train_only():
    def day(k, seed, h_base=1.0):
        rng = np.random.default_rng(seed)
        r = rng.normal(0, h_base, k)
        H = np.clip(0.5 + 0.3 * np.sign(r) + rng.normal(0, 0.05, k), 0, 1)
        S = rng.normal(0, 1, k) + 0.5 * r ** 2
        rows = pl.DataFrame({
            "t": np.arange(k, dtype=np.int64), "i": np.arange(k, dtype=np.int64),
            "rv": r ** 2 + 0.01, "r_h": r, "H": H, "dS": S})
        return {"rows": rows, "r": r, "i": np.arange(k, dtype=np.int64)}
    train = [day(400, i) for i in range(4)]
    test = [day(120, 99)]
    preds, params = vol.fit_models(train, test, n=50, n_starts=3, seed=0)
    assert set(preds["model"]) == {"NULL", "EWMA", "EGARCH", "SINGHA_Q",
                                   "SINGHA_FLAG", "LI_OLS", "LI_Q"}
    h = preds[preds.model == "EWMA"]["h"].to_numpy()
    assert np.isfinite(h[:-1]).all() and (h[:-1] > 0).all()
    for k in ("lambda", "egarch", "c_ewma", "c_eg", "Hq", "ols_a"):
        assert k in params
    hq = preds[preds.model == "SINGHA_Q"]["h"].to_numpy()
    assert np.isfinite(hq).all()
    assert len(np.unique(hq)) <= 6


def test_egarch_fc_n_matches_manual():
    params = {"omega": -0.1, "beta": 0.9, "alpha": 0.1, "gamma": 0.05}
    r = np.array([1.0, -0.5, 2.0, 0.3, -1.0])
    fc = vol.egarch_forecast_n(params, [r], n=3)[0]
    e = np.sqrt(2 / np.pi)
    lh = params["omega"] / (1 - params["beta"])
    lh = max(-50.0, min(50.0, lh))
    for t in range(len(r)):
        z = r[t] / np.exp(0.5 * lh)
        lh1 = (params["omega"] + params["beta"] * lh
               + params["alpha"] * (abs(z) - e) + params["gamma"] * z)
        lh1 = max(-50.0, min(50.0, lh1))
        l2 = params["omega"] + params["beta"] * lh1
        l3 = params["omega"] + params["beta"] * l2
        manual = np.exp(lh1) + np.exp(l2) + np.exp(l3)
        assert fc[t] == pytest.approx(manual)
        lh = lh1


def test_ewma_fc_n_scaling():
    r = np.array([1.0, 2.0, -1.0, 0.5])
    fc = vol.ewma_fc_n([r], 0.5, 4.0, n=50)[0]
    h1 = 0.5 * 4.0 + 0.5 * 1.0
    assert fc[0] == pytest.approx(50 * h1)
    h2 = 0.5 * h1 + 0.5 * 4.0
    assert fc[1] == pytest.approx(50 * h2)


def test_trades_frame_toy():
    """action=1 add + action=2 pairs; first leg per trade_id = aggressor."""
    from qr_pipe.mm.tape import RawTape
    ev = [
        dict(action=1, side=0, order_id=11, volume=10, trade_id=-1, ts=0),
        dict(action=1, side=1, order_id=21, volume=10, trade_id=-1, ts=0),
        dict(action=2, side=0, order_id=11, volume=4, trade_id=100, ts=NS),
        dict(action=2, side=1, order_id=21, volume=4, trade_id=100, ts=NS),
        dict(action=2, side=0, order_id=11, volume=6, trade_id=101, ts=NS),
        dict(action=2, side=1, order_id=22, volume=6, trade_id=101, ts=NS),
        dict(action=2, side=0, order_id=12, volume=7, trade_id=102, ts=NS),
        dict(action=2, side=1, order_id=23, volume=7, trade_id=102, ts=NS),
    ]
    n = len(ev)
    tape = RawTape(
        ts=np.array([e["ts"] for e in ev], np.int64),
        action=np.array([e["action"] for e in ev], np.int32),
        side=np.array([e["side"] for e in ev], np.int8),
        order_id=np.array([e["order_id"] for e in ev], np.int64),
        price=np.zeros(n, np.int64),
        volume=np.array([e["volume"] for e in ev], np.int64),
        trade_id=np.array([e["trade_id"] for e in ev], np.int64),
        trade_price=np.full(n, -1, np.int64))
    fr = {"ts": np.array([NS], np.int64), "seg": np.zeros(1, np.int64),
          "trad": np.ones(1, bool), "valid": np.ones(1, bool),
          "mid_px": np.array([100.0]),
          "tape": tape, "keep_ev": np.ones(n, bool)}
    tr = vol.trades_frame(fr)
    assert tr.height == 2
    assert tr["vol"].to_list() == [10.0, 7.0]
    assert (tr["side"] == 0).all()
    assert tr["ts"].to_list() == [NS, NS]


def test_li_packets_path(tmp_path, monkeypatch):
    from qr_pipe.mm.config import MMConfig
    store = tmp_path / "store"
    monkeypatch.setenv("QR_STORE", str(store))
    cfg = MMConfig(root=tmp_path)
    p = vol.li_packets_path(cfg, "2025-01-13")
    assert p == (store / "li_packets" / f"levels={vol.LI_LEVELS}"
                 / "market=futures" / "date=2025-01-13" / "part-0.parquet")
    p50 = vol.li_packets_path(cfg, "2025-01-13", levels=50)
    assert "levels=50" in str(p50)


def test_li_ingredients_missing_li_packets_errors(tmp_path, monkeypatch):
    from qr_pipe.mm.config import MMConfig
    store = tmp_path / "store"
    monkeypatch.setenv("QR_STORE", str(store))
    cfg = MMConfig(root=tmp_path)
    fr = {"ts": np.array([0, NS], np.int64), "seg": np.zeros(2, np.int64),
          "bid": np.array([100.0, 100.0]), "ask": np.array([101.0, 101.0]),
          "mid": np.array([100.5, 100.5]),
          "tape": None, "keep_ev": np.zeros(0, bool), "ev_pkt": np.zeros(2),
          "cum_trades": np.zeros(2, np.int64),
          "cum_trvol": np.zeros(2, np.int64)}
    with pytest.raises(FileNotFoundError, match="build_li"):
        vol.li_ingredients(fr, cfg, "2025-01-13", "SiH5")


# ------------------------------------------------------- build_li helpers

def test_build_li_helpers(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    try:
        import build_li as bli
    finally:
        sys.path.pop(0)
    store = tmp_path / "store"
    out = bli.out_path(store, "2025-01-13", 100)
    assert out == (store / "li_packets" / "levels=100" / "market=futures"
                   / "date=2025-01-13" / "part-0.parquet")
    # tmp inside store/research is fine
    ok = bli.check_tmp(store / "research" / "li_tmp", store)
    assert ok.is_absolute()
    for bad in (store, store / "lob_snapshots",
                store / "top_of_book" / "market=futures",
                tmp_path):  # tmp_path is parent of store -> forbidden too
        with pytest.raises(ValueError):
            bli.check_tmp(bad, store)
