"""Потоковый экспорт train/val/test для обучения на другой машине.

Каждая строка = один пакет: признаки посчитаны по пакетам <= t,
метки y_move1t_*/y_maxt_* — цепочка непересекающихся activity-окон:
(t, e50v5], (e50v5, e200v20], (e200v20, e500v50]. Метка окна = разница mid
между концом и началом окна: y_move1t_* = |Δmid| > 1 тика, y_maxt_* =
знаковый Δmid в тиках (0 в мёртвой зоне ±1 тик).
Purge: из хвоста train выкидываются строки, чьё окно разрешения (по самой
длинной метке) заходит в val. Между днями purge не нужен (метки не пересекают день).

Признаки: только ideas_* (custom-клоки + depth/context + стандартные клоки);
базовые пакетные колонки в датасет не идут.

Запуск: python export_ml_dataset.py
"""
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

STORE = Path(os.environ.get('QR_TEST_STORE', r'C:\QR_pipe\store_test'))
PROFILE = Path(r'C:\QR_pipe\qr_pipe\config\features-forts-custom.toml')
NAME = 'ideas_custom_v2'
OUT = STORE / 'ml_datasets' / NAME
SYMBOL = 'SiH5'
DATE_TRAIN, DATE_TEST = '2025-01-22', '2025-01-23'
TRAIN_FRAC = 0.70
BATCH = 50_000
# цепочка activity-окон: (t,e50v5] -> (e50v5,e200v20] -> (e200v20,e500v50];
# purge считается по последнему (самому дальнему) edge
SEG_EDGES = [(50, 5), (200, 20), (500, 50)]
MOVE_TICKS = 1
MOVE_LABELS = [f'y_move{MOVE_TICKS}t_e{e}v{v}' for e, v in SEG_EDGES]
MAXT_LABELS = [f'y_maxt_e{e}v{v}' for e, v in SEG_EDGES]
# служебные колонки: не признаки; в датасет идут только ideas_*
META_DROP = {'bar_ns', 'phase', 'tradable', 'warmup', 'crossed', 'symbol', 'ts_ns'}


def keep_feature(name):
    return name not in META_DROP and name.startswith('ideas_')


def day_paths(date):
    f = STORE / 'features' / 'bar=event' / 'market=futures' / f'date={date}' / 'part-0.parquet'
    l = STORE / 'labels' / 'bar=event' / 'market=futures' / f'date={date}' / 'part-0.parquet'
    return f, l


def resolve_distance(n_events, volume, E, V):
    """Пакетов от i до activity-горизонта метки (-1 если не разрешается внутри дня)."""
    cev = np.cumsum(n_events.astype(np.int64))
    cvol = np.cumsum(np.clip(volume.astype(np.int64), 0, None))
    n = len(cev)
    jt = np.maximum(np.searchsorted(cev, cev + E, 'left'),
                    np.searchsorted(cvol, cvol + V, 'left'))
    return np.where(jt < n, jt - np.arange(n), -1)


def price_level(name):
    """Абсолютные уровни цены — нестационарны между днями (оставляем, но помечаем).
    Диффы/разности уровней (diff_, _minus_) стационарнее и не помечаются."""
    if 'diff' in name or 'minus' in name:
        return False
    if 'mid_ticks' in name:
        return True
    if name.endswith('_px') or name.endswith('_vwap') or 'last_print_price' in name:
        return True
    if name in {'mid', 'mid_first', 'mid_last', 'mid_hi', 'mid_lo',
                'microprice', 'vwap', 'notional'}:
        return True
    return False


def out_schema(fschema, label_cols):
    fields, feats = [pa.field('ts_ns', pa.int64()), pa.field('date', pa.string())], []
    for f in fschema:
        if not keep_feature(f.name):
            continue
        t = pa.float32() if pa.types.is_floating(f.type) else (
            pa.int64() if pa.types.is_integer(f.type) else f.type)
        fields.append(pa.field(f.name, t)); feats.append(f.name)
    for c in label_cols:
        fields.append(pa.field(c, pa.float32() if c.startswith('y_maxt_') else pa.int8()))
    return pa.schema(fields), feats


def convert(batch, labels, schema, date):
    cols = {'ts_ns': pc.cast(batch['ts_ns'], pa.int64()),
            'date': pa.array([date] * batch.num_rows, pa.string())}
    for f in schema:
        if f.name in cols:
            continue
        src = labels[f.name] if f.name in labels.column_names else batch[f.name]
        cols[f.name] = pc.cast(src, f.type, safe=False)
    arrs = [cols[f.name].combine_chunks() if isinstance(cols[f.name], pa.ChunkedArray) else cols[f.name] for f in schema]
    return pa.RecordBatch.from_arrays(arrs, schema=schema)


def export():
    OUT.mkdir(parents=True, exist_ok=True)
    ftr, ltr = day_paths(DATE_TRAIN)
    label_cols = [c for c in pq.read_schema(ltr).names if c.startswith('y_')]
    schema, feats = out_schema(pq.read_schema(ftr), label_cols)
    writers = {s: pq.ParquetWriter(OUT / f'{s}.parquet', schema, compression='zstd',
                                   compression_level=3) for s in ('train', 'val', 'test')}
    stats = {}
    for date in (DATE_TRAIN, DATE_TEST):
        fp, lp = day_paths(date)
        L = pq.read_table(lp)
        base = pq.read_table(fp, columns=['ts_ns', 'n_events', 'volume'])
        assert base.num_rows == L.num_rows
        assert pc.all(pc.equal(base['ts_ns'], L['ts_ns'])).as_py(), f'{date}: features/labels не выровнены'
        ts = base['ts_ns'].cast(pa.int64()).to_numpy()
        assert (np.diff(ts) > 0).all(), 'ts_ns не строго растёт'
        n = base.num_rows
        split = np.full(n, 'test' if date == DATE_TEST else 'val', dtype=object)
        purged = 0
        if date == DATE_TRAIN:
            nev, vol = base['n_events'].to_numpy(), base['volume'].to_numpy()
            dmax = resolve_distance(nev, vol, *SEG_EDGES[-1])
            b = int(n * TRAIN_FRAC)
            idx = np.arange(b)
            leak = (dmax[:b] < 0) | (idx + dmax[:b] >= b)
            split[:b] = np.where(leak, 'purge', 'train')
            purged = int(leak.sum())
            stats['boundary_ts_ns'] = int(base['ts_ns'][b].cast(pa.int64()).as_py())
            stats['train_last_ts_ns'] = int(base['ts_ns'][int(np.flatnonzero(~leak).max())].cast(pa.int64()).as_py())
        offset = 0
        pf = pq.ParquetFile(fp)
        for batch in pf.iter_batches(batch_size=BATCH):
            k = batch.num_rows
            rb = convert(batch, L.slice(offset, k), schema, date)
            sp = split[offset:offset + k]
            for s in ('train', 'val', 'test'):
                m = sp == s
                if m.any():
                    writers[s].write_batch(rb.filter(pa.array(m)))
            offset += k
        assert offset == n
        stats[date] = {'rows': n, 'purged': purged,
                       **{s: int((split == s).sum()) for s in ('train', 'val', 'test')}}
        print(date, stats[date])
    for w in writers.values():
        w.close()

    # баланс бинарных меток и статистика регрессионных
    balance = {}
    for s in ('train', 'val', 'test'):
        t = pq.read_table(OUT / f'{s}.parquet', columns=label_cols)
        entry = {'rows': t.num_rows}
        for c in t.column_names:
            v = t[c].to_numpy(zero_copy_only=False).astype(float)
            if c.startswith('y_move'):
                u, cnt = np.unique(v, return_counts=True)
                entry[c] = {str(k): int(n) for k, n in zip(u, cnt)}
            else:
                v = v[np.isfinite(v)]
                entry[c] = {'mean': round(float(v.mean()), 4), 'std': round(float(v.std()), 3),
                            'p01': round(float(np.quantile(v, 0.01)), 2),
                            'p99': round(float(np.quantile(v, 0.99)), 2)}
        balance[s] = entry
    try:
        commit = subprocess.check_output(['git', '-C', str(PROFILE.parents[1]), 'rev-parse', 'HEAD'],
                                         text=True).strip()
    except Exception:
        commit = None
    meta = {
        'name': NAME, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'symbol': SYMBOL, 'market': 'futures', 'tick': 1.0, 'git_commit': commit,
        'profile_file': PROFILE.name, 'profile_toml': PROFILE.read_text(encoding='utf-8'),
        'profile_sha256': hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        'row_semantics': 'one row per closed packet in continuous:main; features use packets <= ts_ns; '
                         'labels resolve strictly after ts_ns over a chain of non-overlapping '
                         'activity windows',
        'splits': {'train': f'{DATE_TRAIN} first {TRAIN_FRAC:.0%} minus purge',
                   'val': f'{DATE_TRAIN} remaining rows', 'test': f'{DATE_TEST} all rows'},
        'purge': 'train rows whose longest label horizon reaches the train/val boundary are dropped',
        'label_windows': [{'window': f'({"t" if k == 0 else f"e{SEG_EDGES[k-1][0]}v{SEG_EDGES[k-1][1]}"}, '
                                    f'e{e}v{v}]',
                           'baseline': 'mid at window start', 'events': e, 'lots': v}
                          for k, (e, v) in enumerate(SEG_EDGES)],
        'move_threshold_ticks': MOVE_TICKS,
        'labels': label_cols,
        'label_aux': [],
        'label_note': 'y_move1t_* = 1 if |mid[end]-mid[start]| > 1 tick (endpoints only); '
                      'y_maxt_* = signed endpoint mid diff in ticks, 0 inside the ±1t dead zone',
        'features': feats,
        'price_level_features': [c for c in feats if price_level(c)],
        'price_level_note': 'absolute price levels are non-stationary across days; recommended to exclude',
        'stats': stats, 'balance': balance,
        'signals_contract': {'path': str(STORE / 'ml_signals' / NAME / '<model>' / 'date=<YYYY-MM-DD>.parquet'),
                             'columns': {'symbol': 'string', 'ts_ns': 'int64 (same ts_ns as dataset row)',
                                         'score': 'float64 finite, e.g. P(move) or predicted ticks',
                                         'p_move': 'float32 optional for y_move1t_* models'}},
    }
    (OUT / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    for f in sorted(OUT.iterdir()):
        print(f'{f.name:16} {f.stat().st_size / 2**20:9.1f} MB')


if __name__ == '__main__':
    export()
