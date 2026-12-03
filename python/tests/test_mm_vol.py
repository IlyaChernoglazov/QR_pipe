"""Synthetic tests for mm.vol (session mask, targets, entropy, models)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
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

def _marks(seg_ts: list[tuple[int, list[int]]]) -> pl.DataFrame:
    """marks frame: (segment_id, list of mark ts in seconds)."""
    ts, sg = [], []
    for s, tts in seg_ts:
        for t in tts:
            ts.append(t * NS); sg.append(s)
    ts = np.array(ts, np.int64); sg = np.array(sg, np.int64)
    mid = 100.0 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 1e-4, len(ts))))
    mid[~np.isfinite(mid)] = 101.0
    r1 = np.where(np.diff(sg, prepend=sg[0] - 1) == 0,
                  np.r_[np.nan, 1e4 * np.diff(np.log(mid))], np.nan)
    return pl.DataFrame({"ts": ts, "seg": sg, "hour_msk": np.zeros(len(ts), np.int64),
                         "mid": mid, "r1": r1})


def test_decision_rows_rv_and_seg_drop():
    rng = np.random.default_rng(1)
    marks = _marks([(0, list(range(0, 61)))])  # one segment, marks at 0..60s
    r1 = rng.normal(0, 0.5, 61)
    r1[0] = np.nan
    marks = marks.with_columns(pl.Series("r1", r1))
    d = vol.decision_rows(marks, 10)
    # t in {10,..,60}: RV = sum r1^2 over (t-10, t]
    assert len(d) == 6
    i1 = 11
    assert np.isclose(d["rv"][0], np.nansum(r1[1:i1] ** 2))
    # r_h matches log mid over the bar
    assert np.isclose(d["r_h"][0], 1e4 * np.log(marks["mid"][10] / marks["mid"][0]))


def test_decision_rows_cross_segment_excluded():
    marks = _marks([(0, list(range(0, 11))), (1, list(range(100, 111)))])
    d = vol.decision_rows(marks, 10)
    # t is the decision time (window start): one window (0,10] per segment
    assert (d["t"].to_numpy() == np.array([0, 100]) * NS).all()


def test_decision_rows_nan_dropped():
    marks = _marks([(0, list(range(0, 31)))])
    r1 = marks["r1"].to_numpy().copy(); r1[15] = np.nan
    marks = marks.with_columns(pl.Series("r1", r1))
    d = vol.decision_rows(marks, 10)
    # the bar covering mark 15 (window (10,20]) is dropped; (0,10],(20,30] remain
    assert (d["t"].to_numpy() == np.array([0, 20]) * NS).all()


# --------------------------------------------------------------- QLIKE/DM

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


def test_entropy_causal_and_segment_reset():
    # 1s marks, two segments; H on a prefix must equal H on the full grid
    n = 300
    rng = np.random.default_rng(5)
    seg = np.r_[np.zeros(n // 2, np.int64), np.ones(n // 2, np.int64)]
    ts = np.arange(n, dtype=np.int64) * NS
    ts[n // 2:] += 3600 * NS  # gap between segments
    mid = 100 + np.cumsum(rng.standard_normal(n) * 0.01)
    vs = rng.integers(0, 10, n).astype(float)
    cut = n // 2 - 10
    H = vol.mark_entropy(ts, seg, mid, vs)
    H_pre = vol.mark_entropy(ts[:cut], seg[:cut], mid[:cut], vs[:cut])
    m = np.isfinite(H_pre)
    assert np.allclose(H[:cut][m], H_pre[m])
    # first marks of seg 1 are NaN again (warm-up restarts after the break)
    assert np.isnan(H[n // 2])


def test_entropy_deterministic_low_vs_random_high():
    n = 2000
    ts = np.arange(n, dtype=np.int64) * NS
    seg = np.zeros(n, np.int64)
    vs = np.tile(np.array([1., 2., 3., 4., 5.]), n // 5)
    # alternating up/down mid -> nearly deterministic transitions
    mid_det = 100 + np.arange(n) * 0.01 * np.tile([1., -1.], n // 2)
    H_det = vol.mark_entropy(ts, seg, mid_det, vs)
    rng = np.random.default_rng(0)
    mid_rnd = 100 + np.cumsum(rng.standard_normal(n) * 0.05)
    H_rnd = vol.mark_entropy(ts, seg, mid_rnd, rng.integers(1, 100, n).astype(float))
    assert np.nanmedian(H_det[500:]) < np.nanmedian(H_rnd[500:]) - 0.1


def test_feature_rows_columns_and_causality():
    marks = _marks([(0, list(range(0, 61)))])
    marks = marks.with_columns(
        pl.Series("H120", np.linspace(0.2, 0.9, 61)),
        pl.Series("Htc120", np.linspace(0.3, 0.8, 61)),
        pl.Series("tc_age_s", np.zeros(61)),
        pl.Series("tc_flat", np.zeros(61)),
        pl.Series("vol_s", np.ones(61)),
        pl.Series("lv_10", np.ones(61)),
        pl.Series("n_ev_10", np.ones(61, dtype=np.int64)),
        pl.Series("hour_msk", np.full(61, 12, dtype=np.int64)))
    d = vol.feature_rows(marks, None, 10)
    assert {"t", "rv", "r_h", "mid_t", "ret_trail", "hour_msk",
            "H120", "Htc120", "lv_10", "n_ev_10", "dS10"} <= set(d.columns)
    # features at t come from the mark AT t (window start)
    i0 = int(np.searchsorted(marks["ts"].to_numpy(), d["t"][0], "right") - 1)
    assert d["H120"][0] == marks["H120"][i0]
    # ret_trail is the return over (t-H, t]; first row has no mark at t-H
    mid = marks["mid"].to_numpy()
    assert np.isnan(d["ret_trail"][0])
    i1 = int(np.searchsorted(marks["ts"].to_numpy(), d["t"][1], "right") - 1)
    assert np.isclose(d["ret_trail"][1], 1e4 * np.log(mid[i1] / mid[i1 - 10]))
    assert np.isnan(d["dS10"][0])  # no li inputs


def _rows(day, n, seed, h_base=1.0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.int64) * 10 * NS
    r = rng.normal(0, h_base, n)
    H = np.clip(0.5 + 0.3 * np.sign(r) + rng.normal(0, 0.05, n), 0, 1)
    S = rng.normal(0, 1, n) + 0.5 * r ** 2
    return pl.DataFrame({
        "t": t, "seg": np.zeros(n, np.int64), "rv": r ** 2 + 0.01, "r_h": r,
        "date": [day] * n, "H120": H, "Htc120": np.clip(H + 0.05, 0, 1),
        "dS10": S, "hour_msk": np.full(n, 12)})


def test_fit_models_shapes_and_train_only():
    train = [_rows(f"d{i}", 300, i) for i in range(4)]
    test = [_rows("t0", 100, 99)]
    preds, params = vol.fit_models(train, test, n_starts=3, seed=0)
    models = set(preds["model"])
    assert models == {"NULL", "EWMA", "EGARCH", "SINGHA1S_Q",
                      "SINGHA1S_FLAG", "SINGHATC_Q", "SINGHATC_FLAG",
                      "LI_OLS", "LI_Q"}
    assert len(preds[preds.model == "NULL"]) == 100
    h = preds[preds.model == "EWMA"]["h"].to_numpy()
    assert np.isfinite(h).all() and (h > 0).all()
    # fitted params present
    for k in ("lambda", "egarch", "c", "Hq", "ols_a", "ols_b"):
        assert k in params
    # SINGHA_Q uses train bucket means: forecast for low-H rows is a
    # constant among <=6 bucket means
    hq = preds[preds.model == "SINGHA1S_Q"]["h"].to_numpy()
    assert np.isfinite(hq).all()
    assert len(np.unique(hq)) <= 6


def test_fit_models_nan_features_drop():
    tr = [_rows(f"d{i}", 300, i) for i in range(3)]
    te = _rows("t0", 50, 7)
    te = te.with_columns(pl.when(pl.col("t") < 250 * NS)
                         .then(np.nan).otherwise(pl.col("H120")).alias("H120"),
                         pl.when(pl.col("t") < 250 * NS)
                         .then(np.nan).otherwise(pl.col("dS10")).alias("dS10"))
    preds, _ = vol.fit_models(tr, [te], n_starts=3, seed=0)
    hq = preds[preds.model == "SINGHA1S_Q"]["h"].to_numpy()
    assert np.isnan(hq[:25]).all() and np.isfinite(hq[25:]).all()
    lo = preds[preds.model == "LI_OLS"]["h"].to_numpy()
    assert np.isnan(lo[:25]).all() and np.isfinite(lo[25:]).all()


def test_ewma_forecast_manual():
    r = np.array([1.0, 2.0, -1.0])
    h = vol.ewma_forecast([r], 0.5, 4.0)[0]
    assert h[0] == 4.0
    assert h[1] == pytest.approx(0.5 * 4 + 0.5 * 1)
    assert h[2] == pytest.approx(0.5 * h[1] + 0.5 * 4)


# ----------------------------------------------------------- trade_entropy

def _trade_fr(seed, n_pkt=400, p_trade=0.5, gap_at=None):
    """Fake packet frame: packets every 2s, a trade on ~p_trade of them."""
    rng = np.random.default_rng(seed)
    ts = np.arange(n_pkt, dtype=np.int64) * 2 * NS
    seg = np.zeros(n_pkt, np.int64)
    if gap_at is not None:
        ts[gap_at:] += 600 * NS
        seg[gap_at:] = 1
    tr = (rng.random(n_pkt) < p_trade).astype(np.int64)
    tr[0] = 1
    return {
        "ts": ts, "seg": seg,
        "valid": np.ones(n_pkt, bool),
        "cum_trades": np.cumsum(tr),
        "cum_trvol": np.cumsum(rng.integers(1, 9, n_pkt) * tr),
        "mid_px": 100 + np.cumsum(rng.standard_normal(n_pkt) * 0.01),
    }


def test_trade_entropy_causal_and_reset():
    fr = _trade_fr(3)
    tr_ts, tr_seg, H = vol.trade_entropy(fr)
    # prefix values identical when later trades are appended
    cut = len(tr_ts) // 2 - 5
    cut_ts = tr_ts[cut]
    n2 = int(np.searchsorted(fr["ts"], cut_ts, "right"))
    fr2 = {k: v[:n2] for k, v in fr.items()}
    t2, s2, H2 = vol.trade_entropy(fr2)
    m = np.isfinite(H2)
    assert np.allclose(H[np.searchsorted(tr_ts, t2)][m], H2[m])
    # staleness: asof value at a mark uses last trade packet <= t
    mk = np.array([tr_ts[100] + NS // 2, tr_ts[101] - 1])
    mk_seg = np.zeros(2, np.int64)
    hv = vol.asof_in_seg(tr_ts, tr_seg, H, mk, mk_seg)
    assert hv[0] == H[100] and hv[1] == H[100]


def test_trade_entropy_resets_at_segment():
    fr = _trade_fr(4, n_pkt=300, gap_at=150)
    tr_ts, tr_seg, H = vol.trade_entropy(fr)
    first_in_seg1 = int(np.searchsorted(tr_seg, 1))
    assert np.isnan(H[first_in_seg1])


# ------------------------------------------------------------- ensure_lob20

def test_ensure_lob20_paths_and_cleanup(tmp_path, monkeypatch):
    from qr_pipe.mm.config import MMConfig
    store = tmp_path / "store"
    raw = store / "raw_events" / "market=futures" / "date=2025-01-13"
    raw.mkdir(parents=True)
    lob_root = tmp_path / "lob20_tmp"
    monkeypatch.setenv("QR_VOL_LOB_ROOT", str(lob_root))
    monkeypatch.setenv("QR_STORE", str(store))
    cfg = MMConfig(root=tmp_path)
    calls = []

    def fake_run(cmd, check):
        calls.append(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        f = (out / "lob_snapshots" / "market=futures"
             / "date=2025-01-13" / "part-0.parquet")
        f.parent.mkdir(parents=True)
        f.write_bytes(b"pq")
        (out / "top_of_book" / "market=futures"
         / "date=2025-01-13").mkdir(parents=True)
        (out / "reports" / "market=futures"
         / "date=2025-01-13").mkdir(parents=True)

    monkeypatch.setattr(vol.subprocess, "run", fake_run)
    marks = pl.DataFrame({"ts": [1]})
    li = pl.DataFrame({"seg": [0]})
    built = []

    def fake_build(cfg_, day, sym, prev_day=None, lob_file=None, lob_levels=20):
        built.append((sym, str(lob_file), lob_levels))
        return marks, li, {"d_max": 19}

    monkeypatch.setattr(vol, "build_day", fake_build)
    got = vol.ensure_lob20(cfg, "2025-01-13", ["SiH5", "USDRUBF"])
    assert got == ["SiH5", "USDRUBF"]
    assert len(calls) == 1 and calls[0][1] == "book"
    assert "--levels" in calls[0] and "20" in calls[0]
    # li cache written under vol dir
    d = vol.vol_dir(cfg)
    assert (d / "SiH5_2025-01-13_li.parquet").exists()
    assert (d / "USDRUBF_2025-01-13_li.parquet").exists()
    # temp day output removed; main store untouched
    assert not (lob_root / "lob_snapshots" / "market=futures"
                / "date=2025-01-13").exists()
    assert not (lob_root / "top_of_book" / "market=futures"
                / "date=2025-01-13").exists()
    assert not (store / "lob_snapshots").exists()
    # second call is a no-op (cache present)
    assert vol.ensure_lob20(cfg, "2025-01-13", ["SiH5"]) == []
    assert len(calls) == 1


def test_ensure_lob20_refuses_store_root(tmp_path, monkeypatch):
    from qr_pipe.mm.config import MMConfig
    store = tmp_path / "store"
    (store / "raw_events" / "market=futures" / "date=2025-01-13"
     ).mkdir(parents=True)
    monkeypatch.setenv("QR_VOL_LOB_ROOT", str(store / "lob_snapshots"))
    monkeypatch.setenv("QR_STORE", str(store))
    cfg = MMConfig(root=tmp_path)
    with pytest.raises(ValueError):
        vol.ensure_lob20(cfg, "2025-01-13", ["SiH5"])
