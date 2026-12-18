"""Tests for mm.volfreeze."""
from __future__ import annotations

import json

import polars as pl
import pytest

from qr_pipe.mm.volfreeze import freeze


def _make_export(tmp_path):
    exp = tmp_path / 'export'
    exp.mkdir()
    run = {'n_map': {'AAA': 4, 'BBB': 2}, 'instruments': ['AAA', 'BBB'],
           'methods': ['RAW', 'AGACI'], 'days': {}}
    (exp / 'run.json').write_text(json.dumps(run))
    rng_day = {'d1': 10_000, 'd2': 20_000}
    for inst in ('AAA', 'BBB'):
        frames = []
        for day, t0 in rng_day.items():
            n = 20
            t = [t0 + i * 5_000_000_000 for i in range(n)]  # 5s apart
            # avail: j+3 within day; last 3 rows overrun
            avail = [min(j + 3, n + 2) for j in range(n)]
            frames.append(pl.DataFrame({
                'inst': inst, 'day': day, 't': t, 'i': list(range(n)),
                'avail': avail, 'y': [10.0] * n, 'h_ewma': [8.0] * n,
                'NGB_MEAN': [12.0] * n, 'RAW_lo': [0.0] * n,
                'RAW_hi': [1.0] * n, 'RAW_warm': [0] * n,
                'AGACI_lo': [-1.0] * n, 'AGACI_hi': [2.0] * n,
                'AGACI_warm': [0] * n,
            }))
        pl.concat(frames).write_parquet(exp / f'{inst}_rows.parquet')
    pl.DataFrame({'inst': ['AAA'], 'day': ['d1'], 'n': [20]}).write_parquet(
        exp / 'day_metrics.parquet')
    pl.DataFrame({'method': ['RAW', 'AGACI'], 'cov': [0.9, 0.9]}).write_parquet(
        exp / 'interval_metrics.parquet')
    pl.DataFrame({'feature': ['x'], 'importance': [1.0]}).write_parquet(
        exp / 'feature_importances.parquet')
    pl.DataFrame({'inst': ['AAA'], 'dm_t': [-2.0]}).write_parquet(
        exp / 'dm.parquet')
    pl.DataFrame({'col': ['m'], 'max_abs_diff': [0.0]}).write_parquet(
        exp / 'truncation.parquet')
    return exp


def test_freeze(tmp_path):
    exp = _make_export(tmp_path)
    out = tmp_path / 'frozen'
    gates = {'interval_gate': {'pass': {'AAA': True}}}
    dest = freeze(exp, out, 'v0', gates=gates,
                  extra_meta={'source_commit': 'abc123'})

    df = pl.read_parquet(dest / 'AAA.parquet')
    assert not any(c.startswith('AGACI_') for c in df.columns)
    assert df['n_trades'].unique().to_list() == [4]
    assert df['sigma2_trade'].unique().to_list() == [pytest.approx(3.0)]
    assert df['sigma2_trade_ewma'].unique().to_list() == [pytest.approx(2.0)]
    assert df['rv_hi'].unique().to_list() == [pytest.approx(2.7182818, rel=1e-6)]
    # horizon_s: j+3 within day -> 15 s; last 3 rows of each day overrun -> null
    d1 = df.filter(pl.col('day') == 'd1')
    assert d1['horizon_s'][:17].to_list() == pytest.approx([15.0] * 17)
    assert d1['horizon_s'][17:].to_list() == [None] * 3
    # interval_metrics: AGACI filtered
    im = pl.read_parquet(dest / 'interval_metrics.parquet')
    assert im['method'].to_list() == ['RAW']
    # optional files copied
    assert (dest / 'dm.parquet').exists()
    assert (dest / 'truncation.parquet').exists()
    # metadata
    meta = json.loads((dest / 'RUN_METADATA.json').read_text())
    assert meta['chosen_interval'] == 'RAW'
    assert 'AGACI' not in meta['run']['methods']
    assert meta['gates'] == gates
    assert meta['extra_meta']['source_commit'] == 'abc123'
    for name, info in meta['files'].items():
        assert len(info['sha256']) == 64, name
    with pytest.raises(FileExistsError):
        freeze(exp, out, 'v0')
    # force works
    freeze(exp, out, 'v0', force=True)
