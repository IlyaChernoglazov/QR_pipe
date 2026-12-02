"""Synthetic tests for mm.clocks: window index, dedupe, pooled stats, thresholds."""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from qr_pipe.mm import clocks
from qr_pipe.mm.tape import RawTape


def _tape(ts, action, trade_id):
    n = len(ts)
    return RawTape(
        ts=np.asarray(ts, np.int64),
        action=np.asarray(action, np.int32),
        side=np.zeros(n, np.int8),
        order_id=np.arange(n, dtype=np.int64),
        price=np.full(n, 100, np.int64),
        volume=np.ones(n, np.int64),
        trade_id=np.asarray(trade_id, np.int64),
        trade_price=np.full(n, -1, np.int64),
    )


def _frame(ts, mid, valid=None, seg=None, cum_trades=None, tradable_s=1.0):
    n = len(ts)
    return {
        "ts": np.asarray(ts, np.int64),
        "is_trade": np.zeros(n, bool),
        "cum_trades": np.asarray(cum_trades if cum_trades is not None else np.zeros(n),
                                 np.int64),
        "mid": np.asarray(mid, np.float64),
        "valid": np.asarray(valid if valid is not None else np.ones(n, bool), bool),
        "seg": np.asarray(seg if seg is not None else np.zeros(n), np.int64),
        "tradable_s": tradable_s,
    }


# ------------------------------------------------------------------ j(i)

def test_window_index_time_with_ties():
    ts = np.array([0, 5, 5, 10, 15, 20], np.int64)
    j = clocks.window_index(ts, 10)
    # i=4 (ts=15): last index with ts <= 5 is index 2 (tie kept)
    assert j.tolist() == [-1, -1, -1, 0, 2, 3]


def test_window_index_events():
    n = 7
    c = np.arange(n, dtype=np.int64)
    j = clocks.window_index(c, 3)
    assert j.tolist() == [-1, -1, -1, 0, 1, 2, 3]


def test_window_index_trades():
    cum = np.array([0, 0, 1, 1, 2, 3, 3, 5], np.int64)
    j = clocks.window_index(cum, 2)
    # i=6 (c=3): last c <= 1 -> idx 3 ; i=7 (c=5): last c <= 3 -> idx 6
    assert j.tolist() == [-1, -1, -1, -1, 1, 3, 3, 6]


# ------------------------------------------------------------------ validity

def test_segment_break_and_invalid_dropped():
    ts = np.arange(10, dtype=np.int64) * 10
    mid = np.arange(10, dtype=np.float64)
    valid = np.ones(10, bool)
    valid[6] = False
    seg = np.array([0] * 5 + [1] * 5, np.int64)
    fr = _frame(ts, mid, valid, seg)
    st = clocks.window_stats(fr, ts, 10, lags=(1,))
    # window i: j=i-1, needs seg_j==seg_i and valid at both endpoints.
    # seg0: i=1..4 ok; i=5 crosses the break; i=6 invalid; i=7's j=6 invalid;
    # seg1: i=8,9 ok -> 4 + 2 windows, each r=1 (mid is arange).
    assert st["n"] == 6
    assert st["s_r"] == pytest.approx(6.0)


def test_packet_ok_requires_tradable():
    # a two-sided non-crossed book in a NON-tradable segment (auction/clearing)
    # must not qualify as a window endpoint
    packets = pl.DataFrame({
        "bid_px": [100.0, 100.0, None, 102.0],
        "ask_px": [101.0, 101.0, 101.0, 101.0],
        "tradable": [True, False, True, True],
    })
    ok = clocks.packet_ok(packets)
    assert ok.tolist() == [True, False, False, False]  # 1: not tradable; 2: one-sided; 3: crossed


def test_cache_file_depends_on_thresh(tmp_path, monkeypatch):
    from qr_pipe.mm import MMConfig

    monkeypatch.setenv("QR_MM_CACHE", str(tmp_path))
    cfg = MMConfig()
    ts = np.arange(200, dtype=np.int64) * 10**9
    rng = np.random.default_rng(0)
    fr = _frame(ts, 100 + np.cumsum(rng.normal(0, 1, 200)))
    monkeypatch.setattr(clocks, "event_frame", lambda *a, **k: fr)
    scales = {"1s": 1_000_000_000}
    th1 = {("events", "fixed"): {"1s": 5}}
    th2 = {("events", "fixed"): {"1s": 7}}
    p1 = clocks.run_symbol_day(cfg, "2025-01-01", "X", th1, scales=scales,
                             verbose=False)
    p1b = clocks.run_symbol_day(cfg, "2025-01-01", "X", th1, scales=scales,
                                verbose=False)
    p2 = clocks.run_symbol_day(cfg, "2025-01-01", "X", th2, scales=scales,
                             verbose=False)
    assert p1 == p1b and p1.exists()          # same thresh -> cached hit
    assert p1 != p2 and p2.exists()           # different thresh -> new file


def test_trade_leg_dedupe():
    # legs of trade 42 at rows 2,3: row 3 dropped; trade -1 rows kept
    ts = [0, 1, 2, 3, 4, 5]
    action = [1, 0, 2, 2, 2, 1]
    tid = [-1, -1, 42, 42, -1, -1]
    keep = clocks.dedupe_trade_legs(_tape(ts, action, tid))
    assert keep.tolist() == [True, True, True, False, True, True]


# ------------------------------------------------------------------ pooling

def _pooled_pair(stats_frames, by):
    df = pl.concat(stats_frames)
    return clocks.combine(df, by=by)


def test_combine_moments_match_numpy():
    rng = np.random.default_rng(0)
    frames, all_r = [], []
    for d in range(3):
        n = 500
        ts = np.arange(n, dtype=np.int64) + d * 10**9
        mid = 1000 + np.cumsum(rng.normal(0, 2, n))
        fr = _frame(ts, mid)
        st = clocks.window_stats(fr, ts, 5, lags=(1,))
        all_r.append(mid[5:] - mid[:-5])  # r_i = mid_i - mid_{i-5}, i>=5
        frames.append(pl.DataFrame([st]))
    r = np.concatenate(all_r)
    summ, _ = _pooled_pair(frames, by=[])
    row = summ.to_dicts()[0]
    assert row["n_windows"] == len(r)
    assert row["mean_r"] == pytest.approx(r.mean())
    assert row["std_r"] == pytest.approx(r.std())
    # excess kurtosis via scipy if present, else manual
    m = r.mean()
    v = ((r - m) ** 2).mean()
    m4 = ((r - m) ** 4).mean()
    assert row["excess_kurtosis"] == pytest.approx(m4 / v**2 - 3, rel=1e-6)


def test_combine_groupby_empty():
    fr = _frame([0, 1], [1.0, 2.0])
    st = clocks.window_stats(fr, fr["ts"], 5, lags=(1,))
    df = pl.DataFrame([st])
    summ, tod = clocks.combine(df, by=[])
    assert summ["n_windows"][0] == 0


def test_pooled_acf_matches_direct():
    rng = np.random.default_rng(1)
    n = 4000
    ts = np.arange(n, dtype=np.int64)
    # autocorrelated squared returns: AR(1)-ish volatility
    eps = rng.normal(0, 1, n)
    vol = np.exp(np.convolve(rng.normal(0, 0.3, n), np.ones(20) / 20, "same"))
    mid = 500 + np.cumsum(eps * vol)
    fr = _frame(ts, mid)
    W = 4
    st = clocks.window_stats(fr, ts, W, lags=(1, 2))
    df = pl.DataFrame([st])
    summ, _ = clocks.combine(df, by=[])
    r = mid[W:] - mid[:-W]  # r_i for i >= W (W-step returns)
    r2 = r * r
    for k in (1, 2):
        # pairs (window i, window i-k*W), both valid: i >= (k+1)*W
        x = r2[k * W:]
        y = r2[: len(x)]
        direct = np.corrcoef(x, y)[0, 1]
        assert summ[f"acf_r2_{k}"][0] == pytest.approx(direct, abs=1e-9)
    # lag-1 return autocorr
    x = r[W:]
    y = r[: len(x)]
    assert summ["acf_r_1"][0] == pytest.approx(np.corrcoef(x, y)[0, 1], abs=1e-9)


# ------------------------------------------------------------------ thresholds

def test_adaptive_rates_causal_and_seeded():
    rates = [10.0, 20.0, 40.0, 80.0]
    lam = clocks.adaptive_rates(rates, span=5)
    alpha = 2 / 6
    assert lam[0] == pytest.approx(10.0)              # seeded with day-1 rate
    assert lam[1] == pytest.approx(alpha * 10 + (1 - alpha) * 10)
    assert lam[2] == pytest.approx(alpha * 20 + (1 - alpha) * lam[1])
    # causality: lam[d] must not depend on rates[d]
    lam2 = clocks.adaptive_rates([10.0, 20.0, 999.0, 80.0], span=5)
    assert lam2[0] == lam[0] and lam2[1] == lam[1] and lam2[2] == lam[2]


def test_fixed_threshold():
    assert clocks.fixed_threshold(1_000_000, 10_000.0, 1_000_000_000) == 100
    assert clocks.fixed_threshold(3, 10_000.0, 1_000_000_000) == 1  # clamped
    assert clocks.fixed_threshold(100, 0.0, 1_000_000_000) == 1


# ------------------------------------------------------------------ ToD

def test_tod_buckets_msk_offset():
    # windows end at 00:20 and 00:40 UTC -> MSK 03:20 and 03:40
    # bucket = floor(msk_minutes/30): 03:20 -> 6, 03:40 -> 7 (ts=0 is warm-up)
    ts = np.array([0, 20 * 60 * 1e9, 40 * 60 * 1e9], np.int64)
    mid = np.array([1.0, 2.0, 4.0])
    fr = _frame(ts, mid)
    st = clocks.window_stats(fr, ts, 1, lags=(1,))
    n = st["tod_n"]
    assert n[6] == 1 and n[7] == 1 and sum(n) == 2
    # |r| = 1, 2
    assert st["tod_sabs"][6] == pytest.approx(1.0)
    assert st["tod_sabs"][7] == pytest.approx(2.0)


def test_tod_table_rel_means():
    ts = np.array([0, 30 * 60 * 1e9], np.int64)  # MSK 03:00 and 03:30 -> buckets 6,7
    fr = _frame(ts, [1.0, 3.0])
    st = clocks.window_stats(fr, ts, 1, lags=(1,))
    df = pl.DataFrame([st])
    _, tod = clocks.combine(df, by=[], tod_min_n=0)
    rows = {r["bucket"]: r for r in tod.to_dicts()}
    assert rows[7]["mean_abs_r"] == pytest.approx(2.0)  # |3-1| at MSK 03:30
    assert rows[7]["rel_abs_r"] == pytest.approx(1.0)


# ------------------------------------------------------------------ clock coord

def test_clock_coord():
    fr = _frame([10, 20, 30], [1.0, 1.0, 1.0], cum_trades=[0, 1, 1])
    c, kind = clocks.clock_coord(fr, "time")
    assert kind == "ns" and c.tolist() == [10, 20, 30]
    c, kind = clocks.clock_coord(fr, "events")
    assert kind == "count" and c.tolist() == [0, 1, 2]
    c, kind = clocks.clock_coord(fr, "trades")
    assert kind == "count" and c.tolist() == [0, 1, 1]
    with pytest.raises(ValueError):
        clocks.clock_coord(fr, "volume")
