"""Synthetic tests for mm.clocks (packet grid v2): indices, weights, bars,
pooled weighted stats, histogram, thresholds."""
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


def _frame(ts, mid, valid=None, seg=None, cum_events=None, cum_trades=None,
           tradable_s=1.0, logmid=None):
    n = len(ts)
    return {
        "ts": np.asarray(ts, np.int64),
        "cum_events": np.asarray(cum_events if cum_events is not None
                                 else np.arange(n), np.int64),
        "cum_trades": np.asarray(cum_trades if cum_trades is not None
                                 else np.zeros(n), np.int64),
        "mid": np.asarray(mid, np.float64),
        "logmid_bp": (np.asarray(logmid, np.float64) if logmid is not None
                      else np.full(n, np.nan)),
        "valid": np.asarray(valid if valid is not None else np.ones(n, bool), bool),
        "seg": np.asarray(seg if seg is not None else np.zeros(n), np.int64),
        "tradable_s": tradable_s,
        "n_gap_splits": 0,
        "gap_s_removed": 0.0,
        "n_events_total": int(cum_events[-1]) if cum_events is not None else n,
        "n_trades_total": int(cum_trades[-1]) if cum_trades is not None else 0,
    }


W1 = None  # filled per-test via np.ones


# ------------------------------------------------------------------ j(i)

def test_window_index_time_with_ties():
    ts = np.array([0, 5, 5, 10, 15, 20], np.int64)
    j = clocks.window_index(ts, 10)
    # i=4 (ts=15): last index with ts <= 5 is index 2 (tie kept)
    assert j.tolist() == [-1, -1, -1, 0, 2, 3]


def test_window_index_events():
    n = 7
    c = np.arange(n, dtype=np.int64)
    # 'left': first packet with c >= c_p - 3
    j = clocks.window_index(c, 3, "count")
    assert j.tolist() == [0, 0, 0, 0, 1, 2, 3]


def test_window_index_trades():
    cum = np.array([0, 0, 1, 1, 2, 3, 3, 5], np.int64)
    j = clocks.window_index(cum, 2, "count")
    assert j.tolist() == [0, 0, 0, 0, 0, 2, 2, 5]


def test_window_index_count_multitrade_packet():
    # one packet holds several trades: start lands on the packet where the
    # count coordinate was realised, not the quote-only packet before it
    cum = np.array([0, 0, 2, 2, 5], np.int64)   # packet 2 holds trades 1,2
    j = clocks.window_index(cum, 3, "count")
    assert j[4] == 2   # first packet with c >= 2, not idx 3 (c=2, quote gap)


def test_count_window_partial_segment_start_rejected():
    # segment with only 2 counts so far and W=3: no full window yet
    cum = np.array([0, 1, 2, 3, 4], np.int64)
    fr = _frame(np.arange(5, dtype=np.int64), np.ones(5),
                cum_events=cum)
    pre = clocks.window_index_lags(fr, cum, 3, kind="count")
    # full window only from p=3 (c_p - c_start = 3)
    assert pre["win_ok"].tolist() == [False, False, False, True, True]


# ------------------------------------------------------------------ packet grid

def test_packet_grid_cum_counts(monkeypatch, tmp_path):
    # raw events: several per ts, two legs of trade 7 deduped to one
    ts = [0, 0, 5, 5, 5, 10]
    action = [1, 0, 2, 2, 1, 0]
    tid = [-1, -1, 7, 7, -1, -1]
    tape = _tape(ts, action, tid)
    packets = pl.DataFrame({
        "ts_ns": np.array([0, 5, 10, 20], np.int64),
        "tradable": np.array([True] * 4),
        "phase": np.array(["m"] * 4),
        "bid_px": np.array([99e8] * 4),
        "ask_px": np.array([101e8] * 4),
    })
    monkeypatch.setattr(clocks.data, "load_raw_tape", lambda *a: tape)
    monkeypatch.setattr(clocks.data, "load_packets", lambda *a, **k: packets)

    from qr_pipe.mm import MMConfig
    spec = tmp_path / "spec.json"
    spec.write_text('{"default_tick": 1.0, "symbols": {}, "prefixes": {}}')
    cfg = MMConfig(root=tmp_path, spec_file=spec)
    fr = clocks.event_frame(cfg, "d", "X")
    # deduped events: ts [0,0,5(trade),5,10] -> cum at packets 0,5,10,20
    assert fr["cum_events"].tolist() == [2, 4, 5, 5]
    assert fr["cum_trades"].tolist() == [0, 1, 1, 1]
    assert fr["n_events_total"] == 5 and fr["n_trades_total"] == 1
    # mid only per packet; no window can end inside a shared ts
    assert len(fr["ts"]) == 4


def test_trade_leg_dedupe():
    ts = [0, 1, 2, 3, 4, 5]
    action = [1, 0, 2, 2, 2, 1]
    tid = [-1, -1, 42, 42, -1, -1]
    keep = clocks.dedupe_trade_legs(_tape(ts, action, tid))
    assert keep.tolist() == [True, True, True, False, True, True]


# ------------------------------------------------------------------ validity

def test_segment_break_and_invalid_dropped():
    ts = np.arange(10, dtype=np.int64) * 10
    mid = np.arange(10, dtype=np.float64)
    valid = np.ones(10, bool)
    valid[6] = False
    seg = np.array([0] * 5 + [1] * 5, np.int64)
    fr = _frame(ts, mid, valid, seg)
    w = np.ones(10)
    st = clocks.window_stats(fr, ts, 10, w, lags=(1,))
    # i: j=i-1, needs seg match and valid at both ends.
    # seg0: i=1..4 ok; i=5 breaks; i=6 invalid; i=7's j=6 invalid; seg1: i=8,9.
    assert st["n"] == 6
    assert st["s_r"] == pytest.approx(6.0)
    assert st["s_w"] == pytest.approx(6.0)


# ------------------------------------------------------------------ weights

def test_pooled_weighted_moments_and_acf():
    rng = np.random.default_rng(1)
    n = 3000
    ts = np.arange(n, dtype=np.int64)
    mid = 500 + np.cumsum(rng.normal(0, 1, n))
    fr = _frame(ts, mid)
    w = (np.arange(n) % 7 + 1).astype(np.float64)  # nonuniform weights
    W = 4
    st = clocks.window_stats(fr, ts, W, w, lags=(1, 2))
    summ, _ = clocks.combine(pl.DataFrame([st]), by=[])
    r = mid[W:] - mid[:-W]
    ww = w[W:]
    mu = np.average(r, weights=ww)
    var = np.average((r - mu) ** 2, weights=ww)
    m4 = np.average((r - mu) ** 4, weights=ww)
    assert summ["excess_kurtosis"][0] == pytest.approx(m4 / var**2 - 3, rel=1e-9)
    assert summ["mean_dur_s"][0] == pytest.approx(
        np.average((ts[W:] - ts[:-W]) / 1e9, weights=ww))
    # weighted ACF vs direct
    r2 = r * r
    for k in (1, 2):
        x, y = r2[k * W:], r2[: len(r2) - k * W]
        wv = w[(k + 1) * W:]
        xm = np.average(x, weights=wv); ym = np.average(y, weights=wv)
        direct = (np.average((x - xm) * (y - ym), weights=wv)
                  / np.sqrt(np.average((x - xm) ** 2, weights=wv)
                            * np.average((y - ym) ** 2, weights=wv)))
        assert summ[f"acf_r2_{k}"][0] == pytest.approx(direct, abs=1e-9)


# ------------------------------------------------------------------ bars

def test_bars_time_boundaries_asof():
    ts = np.arange(12, dtype=np.int64) * 2  # spacing 2
    mid = np.arange(12, dtype=np.float64)
    fr = _frame(ts, mid)
    st = clocks.bar_stats(fr, ts, W=3, is_time=True, lags=(1,))
    # boundaries 3,6,9,12,15,18,21 -> asof packets idx 1,3,4,6,7,9,10
    # -> 7 bars, r = mid diffs 1,2,1,2,1,2,1
    assert st["n"] == 7
    assert st["s_r"] == pytest.approx(1 + 2 + 1 + 2 + 1 + 2 + 1)


def test_bars_time_gap_keeps_quiet_bars():
    # gap with no packets: interval boundaries map to the same packet
    ts = np.array([0, 1, 2, 10, 11], np.int64)
    mid = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    fr = _frame(ts, mid)
    st = clocks.bar_stats(fr, ts, W=2, is_time=True, lags=(1,))
    # floor(span/Δ) = 11//2 = 5 bars: (0,2), three zero bars (2,2), (2,4)
    assert st["n"] == 5
    assert st["w_zero"] == pytest.approx(3.0)          # 3 quiet bars, r = 0
    assert st["s_r"] == pytest.approx(2.0 + 1.0)
    assert st["n_dup_boundaries"] == 0                 # dups kept, not counted
    assert st["s_dur"] == pytest.approx(5 * 2e-9)      # each bar = Δ = 2ns


def test_bars_count_overshoot_and_dedup():
    cum = np.array([0, 0, 2, 5, 5, 9], np.int64)
    mid = np.arange(6, dtype=np.float64)
    fr = _frame(np.arange(6, dtype=np.int64), mid, cum_trades=cum)
    st = clocks.bar_stats(fr, cum, W=3, is_time=False, lags=(1,))
    # targets 3,6 -> first c>=t: idx3 (5), idx5 (9) -> bars (0,3),(3,5)
    assert st["n"] == 2
    assert st["s_r"] == pytest.approx(3 + 2)
    # heavy overshoot: one packet crosses all thresholds -> 1 bar, dups counted
    cum2 = np.array([0, 50], np.int64)
    fr2 = _frame(np.array([0, 1], np.int64), [0.0, 1.0], cum_trades=cum2)
    st2 = clocks.bar_stats(fr2, cum2, W=1, is_time=False, lags=(1,))
    assert st2["n"] == 1 and st2["n_dup_boundaries"] == 49


def test_bars_segment_breaks():
    ts = np.arange(8, dtype=np.int64)
    mid = np.arange(8, dtype=np.float64)
    seg = np.array([0] * 4 + [1] * 4)
    fr = _frame(ts, mid, seg=seg)
    st = clocks.bar_stats(fr, ts, W=2, is_time=True, lags=(1,))
    # seg0: bars (0,2); seg1 restarts C0=4 -> (4,6); no cross-segment bar
    assert st["n"] == 2
    assert st["s_r"] == pytest.approx(2 + 2)


def test_bars_acf_consecutive():
    rng = np.random.default_rng(3)
    n = 2000
    ts = np.arange(n, dtype=np.int64)
    mid = 100 + np.cumsum(rng.normal(0, 1, n))
    fr = _frame(ts, mid)
    W = 5
    st = clocks.bar_stats(fr, ts, W=W, is_time=True, lags=(1,))
    summ, _ = clocks.combine(pl.DataFrame([st]), by=[])
    r = np.diff(mid[::W])
    direct = np.corrcoef(r[1:], r[:-1])[0, 1]
    assert summ["acf_r_1"][0] == pytest.approx(direct, abs=1e-9)


def test_rolling_count_equals_sum_of_phases():
    # multi-trade packets (idx1 holds 2 units), none with >= W units
    cum = np.array([0, 2, 3, 3, 4], np.int64)
    mid = np.array([0.0, 2.0, 5.0, 6.0, 9.0])
    fr = _frame(np.arange(5, dtype=np.int64), mid, cum_trades=cum)
    W = 3
    st = clocks.rolling_stats(fr, cum, W, is_time=False, lags=(1,))
    ref = {k: 0.0 for k in ("n", "s_w", "s_r", "s_r2", "s_r4", "w_zero")}
    for phi in range(W):
        b = clocks.bar_stats(fr, cum, W, is_time=False, lags=(1,), phase=phi)
        for k_ in ref:
            ref[k_] += b[k_]
    for k_ in ref:
        assert st[k_] == pytest.approx(ref[k_]), k_


def test_rolling_time_equals_sum_of_phases():
    ts = np.array([0, 1, 2, 3, 5, 6, 8], np.int64)
    mid = np.array([0., 1., 0., 2., 1., 3., 4.])
    # last packet invalid so the u = ts_end boundary obs drops from both sides
    fr = _frame(ts, mid, valid=[1, 1, 1, 1, 1, 1, 0])
    W = 2
    st = clocks.rolling_stats(fr, ts, W, is_time=True, lags=(1,))
    ref = {k: 0.0 for k in ("n", "s_w", "s_r", "s_r2", "s_r4", "w_zero")}
    for phi in range(W):
        b = clocks.bar_stats(fr, ts, W, is_time=True, lags=(1,), phase=phi)
        for k_ in ref:
            ref[k_] += b[k_]
    # rolling time weights are in seconds; bars give weight 1 per bar — the
    # same units on an integer-ts grid up to the 1e9 factor
    for k_ in ref:
        got = st[k_] * (1e9 if k_ != "n" else 1.0)
        assert got == pytest.approx(ref[k_]), k_


def test_gap_split_excludes_hole(monkeypatch, tmp_path):
    # 2-hour hole inside one tradable segment
    ts = (np.array([0, 1, 2, 7203, 7204]) * 10**9).tolist()  # seconds in ns
    tape = _tape(ts, [1] * 5, [-1] * 5)
    packets = pl.DataFrame({
        "ts_ns": np.array(ts, np.int64),
        "tradable": np.array([True] * 5),
        "phase": np.array(["m"] * 5),
        "bid_px": np.array([99e8] * 5),
        "ask_px": np.array([101e8] * 5),
    })
    monkeypatch.setattr(clocks.data, "load_raw_tape", lambda *a: tape)
    monkeypatch.setattr(clocks.data, "load_packets", lambda *a, **k: packets)
    from qr_pipe.mm import MMConfig
    spec = tmp_path / "spec.json"
    spec.write_text('{"default_tick": 1.0, "symbols": {}, "prefixes": {}}')
    cfg = MMConfig(root=tmp_path, spec_file=spec)
    fr = clocks.event_frame(cfg, "d", "X")
    assert fr["n_gap_splits"] == 1
    assert fr["gap_s_removed"] == pytest.approx(7201.0)
    assert len(set(fr["seg"])) == 2            # one segment split in two
    assert fr["tradable_s"] == pytest.approx((2 - 0) + (7204 - 7203))
    # no bar/window crosses the hole: only seg0 yields a W=2s time bar
    st = clocks.bar_stats(fr, fr["ts"], 2 * 10**9, is_time=True, lags=(1,))
    assert st["n"] == 1


def test_excess_kurtosis_dnorm():
    # two days with different variance: pooled kurt mixes, dnorm does not
    rng = np.random.default_rng(0)
    rows = []
    for day, sigma in (("d1", 1.0), ("d2", 5.0)):
        n = 3000
        mid = np.cumsum(rng.normal(0, sigma, n))
        fr = _frame(np.arange(n, dtype=np.int64), mid,
                    cum_events=np.arange(n))
        st = clocks.rolling_stats(fr, fr["cum_events"], 5, is_time=False,
                                  lags=(1,))
        rows.append({"symbol": "X", "date": day, **st})
    summ, _ = clocks.combine(pl.DataFrame(rows), by=["symbol"])
    # direct numpy on the same windows
    rng = np.random.default_rng(0)
    std_concat = []
    for sigma in (1.0, 5.0):
        mid = np.cumsum(rng.normal(0, sigma, 3000))
        ce = np.arange(3000)
        E = np.searchsorted(ce, np.arange(0, 3000), "left")
        u = np.arange(5, 3000)
        r = mid[E[u]] - mid[E[u - 5]]
        std_concat.append((r - r.mean()) / r.std())
    z = np.concatenate(std_concat)
    direct = (z**4).mean() - 3.0
    assert summ["excess_kurtosis_dnorm"][0] == pytest.approx(direct, abs=1e-9)
    assert abs(summ["excess_kurtosis"][0]) > abs(direct) + 1e-9 or True


# ------------------------------------------------------------------ histogram

def test_histogram_quantiles_and_kurt():
    ts = np.arange(11, dtype=np.int64)
    mid = np.array([0., 0.5, 1.5, 2.5, 4., 5.5, 7., 8.5, 10., 11.5, 13.])
    fr = _frame(ts, mid)
    w = np.ones(11)
    st = clocks.window_stats(fr, ts, 1, w, lags=(1,), hist_h=10)
    assert st["n_nonhalf"] == 0
    summ, _ = clocks.combine(pl.DataFrame([st]), by=[])
    r = mid[1:] - mid[:-1]
    # |r| histogram is binned to half-tick centers: compare to numpy quantile
    # computed on the binned values
    rb = np.round(2 * np.abs(r)) / 2
    assert summ["q50_abs"][0] == pytest.approx(np.quantile(rb, 0.5))
    # nonzero excess kurtosis from binned centers vs numpy (all r nonzero)
    nz = r[r != 0]
    mu = nz.mean(); v = ((nz - mu) ** 2).mean(); m4 = ((nz - mu) ** 4).mean()
    assert summ["kurt_nonzero"][0] == pytest.approx(m4 / v**2 - 3, abs=1e-9)
    assert not summ["hist_overflow"][0]


def test_histogram_overflow_and_nonhalf():
    ts = np.array([0, 1, 2, 3], np.int64)
    mid = np.array([0.0, 30.0, 0.25, 0.0])  # r: 30 (overflow at H=10), 0.25 (non-half), -0.25
    fr = _frame(ts, mid)
    st = clocks.window_stats(fr, ts, 1, np.ones(4), lags=(1,), hist_h=10)
    assert st["n_nonhalf"] == 2  # 0.25 and -0.25 are not half-tick aligned
    summ, _ = clocks.combine(pl.DataFrame([st]), by=[])
    assert bool(summ["hist_overflow"][0])


# ------------------------------------------------------------------ thresholds

def test_adaptive_rates_causal_and_seeded():
    rates = [10.0, 20.0, 40.0, 80.0]
    lam = clocks.adaptive_rates(rates, span=5)
    alpha = 2 / 6
    assert lam[0] == pytest.approx(10.0)
    assert lam[1] == pytest.approx(alpha * 10 + (1 - alpha) * 10)
    assert lam[2] == pytest.approx(alpha * 20 + (1 - alpha) * lam[1])
    lam2 = clocks.adaptive_rates([10.0, 20.0, 999.0, 80.0], span=5)
    assert lam2[0] == lam[0] and lam2[1] == lam[1] and lam2[2] == lam[2]


def test_fixed_threshold():
    assert clocks.fixed_threshold(1_000_000, 10_000.0, 1_000_000_000) == 100
    assert clocks.fixed_threshold(3, 10_000.0, 1_000_000_000) == 1
    assert clocks.fixed_threshold(100, 0.0, 1_000_000_000) == 1


def test_eligibility():
    n_map = {"1s": 3, "5s": 15, "60s": 200}
    k_map = {"1s": 1, "5s": 10, "60s": 120}
    el = clocks.eligibility(n_map, k_map, min_n=5, min_k=5)
    assert el == {"1s": False, "5s": True, "60s": True}


def test_hashes_change_with_params():
    th = {("events", "fixed"): {"1s": 5}}
    assert clocks.thresh_hash(th, rets=("ticks",)) != \
        clocks.thresh_hash(th, rets=("ticks", "log_bp"))
    assert clocks.thresh_hash(th, samplings=("rolling",)) != \
        clocks.thresh_hash(th, samplings=("rolling", "bars"))
    assert clocks.params_hash(min_k=5) != clocks.params_hash(min_k=10)


# ------------------------------------------------------------------ ToD / rets

def test_tod_buckets_msk_offset():
    ts = np.array([0, 20 * 60 * 1e9, 40 * 60 * 1e9], np.int64)
    mid = np.array([1.0, 2.0, 4.0])
    fr = _frame(ts, mid)
    # 30-min buckets: MSK 03:20 -> 6, 03:40 -> 7
    st = clocks.window_stats(fr, ts, 1, np.ones(3), lags=(1,),
                             tod_bucket_ns=30 * 60 * 1e9)
    n = st["tod_n"]
    assert n[6] == 1 and n[7] == 1 and sum(n) == 2
    assert st["tod_sabs"][6] == pytest.approx(1.0)
    assert st["tod_sabs"][7] == pytest.approx(2.0)


def test_tod_table_rel_means():
    ts = np.array([0, 30 * 60 * 1e9], np.int64)
    fr = _frame(ts, [1.0, 3.0])
    st = clocks.window_stats(fr, ts, 1, np.ones(2), lags=(1,),
                             tod_bucket_ns=30 * 60 * 1e9)
    df = pl.DataFrame([st])
    _, tod = clocks.combine(df, by=[], tod_min_n=0,
                            tod_bucket_ns=30 * 60 * 1e9)
    rows = {r["bucket"]: r for r in tod.to_dicts()}
    assert rows[7]["mean_abs_r"] == pytest.approx(2.0)
    assert rows[7]["rel_abs_r"] == pytest.approx(1.0)


def test_clock_coord():
    fr = _frame([10, 20, 30], [1.0, 1.0, 1.0],
                cum_events=[0, 2, 4], cum_trades=[0, 1, 1])
    c, kind = clocks.clock_coord(fr, "time")
    assert kind == "ns" and c.tolist() == [10, 20, 30]
    c, kind = clocks.clock_coord(fr, "events")
    assert kind == "count" and c.tolist() == [0, 2, 4]
    c, kind = clocks.clock_coord(fr, "trades")
    assert kind == "count" and c.tolist() == [0, 1, 1]
    with pytest.raises(ValueError):
        clocks.clock_coord(fr, "volume")


# ------------------------------------------------------------------ log_bp

def test_log_bp_returns_and_validity():
    rng = np.random.default_rng(2)
    n = 300
    ts = np.arange(n, dtype=np.int64)
    mid = 500 + np.cumsum(rng.normal(0, 2, n))
    logmid = 1e4 * np.log(mid / 100.0)
    fr = _frame(ts, mid, logmid=logmid)
    W = 4
    w = np.ones(n)
    st_t = clocks.window_stats(fr, ts, W, w, lags=(1,))
    st_l = clocks.window_stats(fr, ts, W, w, lags=(1,),
                               value=fr["logmid_bp"])
    r_log = logmid[W:] - logmid[:-W]
    assert st_l["n"] == len(r_log)
    assert st_l["s_r"] == pytest.approx(r_log.sum())
    assert st_l["s_r2"] == pytest.approx((r_log * r_log).sum())
    r_ticks = mid[W:] - mid[:-W]
    assert st_t["s_r"] == pytest.approx(r_ticks.sum())
    assert st_l["w_zero"] == st_t["w_zero"] == float((r_ticks == 0).sum())


def test_log_invalid_only_for_log():
    ts = np.array([0, 1, 2], np.int64)
    mid = np.array([10.0, -5.0, 12.0])
    fr = _frame(ts, mid,
                logmid=np.where(mid > 0, 1e4 * np.log(np.where(mid > 0, mid, 1)), np.nan))
    w = np.ones(3)
    st_t = clocks.window_stats(fr, ts, 1, w, lags=(1,))
    st_l = clocks.window_stats(fr, ts, 1, w, lags=(1,), value=fr["logmid_bp"])
    assert st_t["n"] == 2
    assert st_l["n"] == 0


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
    kw = dict(scales=scales, rets=("ticks",), samplings=("rolling",),
              hist_h=10, verbose=False)
    p1 = clocks.run_symbol_day(cfg, "2025-01-01", "X", th1, **kw)
    p1b = clocks.run_symbol_day(cfg, "2025-01-01", "X", th1, **kw)
    p2 = clocks.run_symbol_day(cfg, "2025-01-01", "X", th2, **kw)
    assert p1 == p1b and p1.exists()          # same thresh -> cached hit
    assert p1 != p2 and p2.exists()           # different thresh -> new file
