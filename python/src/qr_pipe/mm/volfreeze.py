"""Freeze the vol model (stage S0) export into a versioned, read-only artifact.

Input is the ``10_ngb.ipynb`` "Export artifacts" directory: ``run.json``,
``{inst}_rows.parquet``, ``day_metrics.parquet``,
``interval_metrics.parquet``, ``feature_importances.parquet`` and
optionally ``dm.parquet`` / ``truncation.parquet``. Output is
``<out_dir>/<version>/`` with per-instrument parquet files (AGACI_*
columns dropped, derived columns added), the shared metrics files and a
``RUN_METADATA.json`` describing provenance, units and file hashes.

Derived columns on each {inst}.parquet:

* ``n_trades`` (Int32) -- horizon N from run.json ``n_map``
* ``sigma2_trade`` -- ``NGB_MEAN / n_trades``, model variance per trade
  (bps^2; y and NGB_MEAN are RV over the next N trades of
  1e4*log-mid returns)
* ``sigma2_trade_ewma`` -- ``h_ewma / n_trades`` (EWMA baseline)
* ``rv_lo`` / ``rv_hi`` -- ``exp(RAW_lo)`` / ``exp(RAW_hi)``, chosen 90%
  band at RV level (bps^2)
* ``horizon_s`` (Float32) -- seconds from row t to the close of its
  forward window. ``avail`` is a within-day positional row index into
  the rows of that day (sorted by t): ``horizon_s[j] =
  (t[avail[j]] - t[j]) / 1e9``, null when ``avail[j]`` overruns the day.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

DROP_PREFIX = 'AGACI_'
CHOSE_INTERVAL = 'RAW'
ALPHA = 0.10


def _git_sha(repo: Path) -> str | None:
    try:
        out = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo,
                             capture_output=True, text=True, timeout=15)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def _git_dirty(repo: Path) -> bool | None:
    try:
        out = subprocess.run(['git', 'status', '--porcelain'], cwd=repo,
                             capture_output=True, text=True, timeout=30)
        if out.returncode != 0:
            return None
        return bool(out.stdout.strip())
    except Exception:
        return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _horizon_s(day_df: pl.DataFrame) -> pl.DataFrame:
    """Per-day horizon_s from positional avail index."""
    t = day_df['t'].to_numpy()
    avail = day_df['avail'].to_numpy()
    n = len(t)
    out = [None if a >= n else (t[a] - t[j]) / 1e9
           for j, a in enumerate(avail)]
    hs = pl.Series('horizon_s', out, dtype=pl.Float32)
    assert all(v is None or v >= 0 for v in out), 'negative horizon_s'
    return day_df.with_columns(hs)


def _freeze_inst(export_dir: Path, inst: str, n_trades: int) -> pl.DataFrame:
    df = pl.read_parquet(export_dir / f'{inst}_rows.parquet')
    df = df.drop([c for c in df.columns if c.startswith(DROP_PREFIX)])
    parts = [_horizon_s(p) for _, p in df.group_by('day', maintain_order=True)]
    df = pl.concat(parts)
    return df.with_columns(
        pl.lit(n_trades).cast(pl.Int32).alias('n_trades'),
        (pl.col('NGB_MEAN') / n_trades).alias('sigma2_trade'),
        (pl.col('h_ewma') / n_trades).alias('sigma2_trade_ewma'),
        pl.col('RAW_lo').exp().alias('rv_lo'),
        pl.col('RAW_hi').exp().alias('rv_hi'),
    )


def freeze(export_dir: Path, out_dir: Path, version: str,
           gates: dict | None = None, extra_meta: dict | None = None,
           force: bool = False) -> Path:
    """Freeze a 10_ngb export into ``out_dir/version/``; returns the dir."""
    export_dir = Path(export_dir)
    dest = Path(out_dir) / version
    if dest.exists() and not force:
        raise FileExistsError(f'{dest} exists (use force=True)')
    dest.mkdir(parents=True, exist_ok=True)

    run_meta = json.loads((export_dir / 'run.json').read_text())
    run_meta['methods'] = [m for m in run_meta.get('methods', [])
                           if m != 'AGACI']
    n_map = run_meta['n_map']

    files: dict[str, dict] = {}

    def _record(path: Path, rows: int | None):
        files[path.name] = {'sha256': _sha256(path), 'rows': rows,
                            'bytes': path.stat().st_size}

    for inst in run_meta['instruments']:
        df = _freeze_inst(export_dir, inst, int(n_map[inst]))
        p = dest / f'{inst}.parquet'
        df.write_parquet(p, compression='zstd')
        _record(p, df.height)

    dm_ = pl.read_parquet(export_dir / 'day_metrics.parquet')
    dm_.write_parquet(dest / 'day_metrics.parquet', compression='zstd')
    _record(dest / 'day_metrics.parquet', dm_.height)

    fi = pl.read_parquet(export_dir / 'feature_importances.parquet')
    fi.write_parquet(dest / 'feature_importances.parquet',
                     compression='zstd')
    _record(dest / 'feature_importances.parquet', fi.height)

    im = pl.read_parquet(export_dir / 'interval_metrics.parquet')
    im = im.filter(pl.col('method') != 'AGACI')
    im.write_parquet(dest / 'interval_metrics.parquet',
                     compression='zstd')
    _record(dest / 'interval_metrics.parquet', im.height)

    for name in ('dm.parquet', 'truncation.parquet'):
        src = export_dir / name
        if src.exists():
            fr = pl.read_parquet(src)
            fr.write_parquet(dest / name, compression='zstd')
            _record(dest / name, fr.height)

    repo = Path(__file__).resolve().parents[4]
    meta = {
        'version': version,
        'created_at': datetime.now(timezone.utc).isoformat(),
        'export_dir': str(export_dir),
        'run': run_meta,
        'chosen_interval': CHOSE_INTERVAL,
        'alpha': ALPHA,
        'units': {
            't': 'ns since epoch (UTC)',
            'i': 'row index within day (0-based trade-bar index)',
            'avail': 'within-day positional row index of the row at '
                     'which this row\'s forward window has closed',
            'y': 'realized variance over next n_trades trades, bps^2 '
                 '(sum of squared 1e4*log-mid returns)',
            'h_ewma': 'EWMA variance forecast over the horizon, bps^2',
            'NGB_MEAN': 'NGB variance forecast over the horizon, bps^2',
            'n_trades': 'trade horizon N per instrument (run.json n_map)',
            'sigma2_trade': 'NGB_MEAN / n_trades, model variance per '
                            'trade, bps^2',
            'sigma2_trade_ewma': 'h_ewma / n_trades, bps^2',
            'RAW_lo / RAW_hi': 'chosen 90% band on log(y)',
            'rv_lo / rv_hi': 'exp(RAW_lo/hi), 90% band at RV level, bps^2',
            'horizon_s': 'seconds from t to forward-window close',
            '*_warm': 'interval method in warm-up (band = RAW fallback)',
        },
        'git': {'sha': _git_sha(repo), 'dirty': _git_dirty(repo)},
        'python': platform.python_version(),
        'polars': pl.__version__,
        'files': files,
        'gates': gates,
        'extra_meta': extra_meta,
    }
    meta_p = dest / 'RUN_METADATA.json'
    meta_p.write_text(json.dumps(meta, indent=1))
    _record(meta_p, None)
    meta['files'] = files
    meta_p.write_text(json.dumps(meta, indent=1))
    return dest
