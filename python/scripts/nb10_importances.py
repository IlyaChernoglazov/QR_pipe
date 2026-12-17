"""Feature importances for the nb10 NGB residual model.

One-shot cheap version of nb10's walk-forward: for each instrument it
rebuilds the feature matrix for the last TRAIN_DAYS+1 window, refits the
(frozen) config once, and dumps importance shares vs the __null__ noise
floor -- the same table nb10 cell 21 produces, but without needing the
notebook kernel to be alive.

Usage (Git Bash):
    export QR_START=2026-03-19 QR_END=2026-04-07   # window to fit on
    $PY python/scripts/nb10_importances.py
Env knobs mirror nb10 (QR_NGB_CFG, QR_NGB_MB, QR_NGB_ITERS, ...).
"""
import os
import time
import zlib

import numpy as np
import polars as pl

os.environ.setdefault('QR_VOL_INSTRUMENTS',
                      'fx:CNYRUB_TOM,fx:CNY000000TOD,futures:CNYRUBF,futures:CR')
os.environ.setdefault('QR_START', '2026-03-19')
os.environ.setdefault('QR_END', '2026-04-07')
os.environ.setdefault('QR_VOL_SESSIONS', 'main')
os.environ.setdefault('QR_VOL_CATB_ITERS', '1000')
os.environ.setdefault('QR_VOL_CATB_SEEDS', '2')

from qr_pipe.mm import vol, volcore as VC, volngb as VN  # noqa: E402
from qr_pipe.mm import sample as S  # noqa: E402

TRAIN_DAYS = int(os.environ.get('QR_VOL_TRAIN_DAYS', '14'))
NGB_TUNE_ROWS = int(os.environ.get('QR_NGB_TUNE_ROWS', '80000'))
NGB_VALROWS = int(os.environ.get('QR_NGB_VALROWS', '60000'))
NGB_ITERS = int(os.environ.get('QR_NGB_ITERS', '700'))
NGB_ES = int(os.environ.get('QR_NGB_ES', '40'))
NGB_MB = float(os.environ.get('QR_NGB_MB', '0.15'))
NGB_MAXBIN = int(os.environ.get('QR_NGB_MAXBIN', '64'))
NGB_THREADS = int(os.environ.get('QR_NGB_THREADS', '-1'))
NGB_BASE = os.environ.get('QR_NGB_BASE', 'catb')
CFG = os.environ.get('QR_NGB_CFG', 't5,3,0.06')
_d, _dp, _lr = [x.strip() for x in CFG.split(',')]
FIXED_CFG = {'dist': _d, 'depth': int(_dp), 'min_leaf': 100,
             'lr': float(_lr), 'minibatch': NGB_MB, 'base': NGB_BASE,
             'max_bin': NGB_MAXBIN, 'threads': NGB_THREADS}

MKT_SRC = {'CNYRUB_TOM': 'CR', 'CNY000000TOD': 'CR',
           'CNYRUBF': 'CNYRUB_TOM', 'CR': 'CNYRUB_TOM'}

SMP = S.load_sample()
SMP.report()
INSTS = SMP.inst_keys
N_MAP = vol.n_trades_map(SMP, SMP.items(), INSTS)
data, mkt, mkt_init, FEATS = VC.build_core_data(SMP, N_MAP, MKT_SRC)


def _xmat(rows_list, feats):
    return np.column_stack([
        np.concatenate([r[c].to_numpy() if c in r.columns
                        else np.full(r.height, np.nan)
                        for r in rows_list])
        for c in feats]).astype(np.float64)


def _stride(n_rows, kmax):
    k = max(1, int(np.ceil(n_rows / kmax)))
    return np.arange(0, n_rows, k)


fi_all = []
for inst in INSTS:
    dlist = SMP.days(inst)
    n = N_MAP[inst]
    tr_days = dlist[-TRAIN_DAYS:]
    recs = [data[(inst, dd)] for dd in tr_days
            if data[(inst, dd)]['rows'].height > 0]
    if len(recs) < 4:
        print(inst, 'skip: too few days'); continue
    tf = time.time()
    fit = VC.ewma_vertox_fit(
        [v['tr']['r'].to_numpy() for v in recs],
        [v['i'] for v in recs],
        [v['rows']['rv'].to_numpy() for v in recs], n=n)
    h_tr, _ = VC.ewma_day_preds(
        fit, [v['tr']['r'].to_numpy() for v in recs],
        [v['i'] for v in recs], n)
    rows_tr = [v['rows'].with_columns(
        pl.Series('log_h_ewma', np.log(np.clip(hh, 1e-30, None))))
        for v, hh in zip(recs, h_tr)]
    Xtr = _xmat(rows_tr, FEATS[inst])
    Xtr = np.column_stack([Xtr, np.random.default_rng(
        zlib.crc32(f'{inst}|ngb_tr'.encode()) % 2**32
    ).normal(size=Xtr.shape[0])])
    ztr = np.concatenate([
        VN.log_target(v['rows']['rv'].to_numpy())
        - np.log(np.clip(hh, 1e-30, None))
        for v, hh in zip(recs, h_tr)])
    nlast = recs[-1]['rows'].height
    cut = Xtr.shape[0] - nlast
    Xa, za = Xtr[:cut][_stride(cut, NGB_TUNE_ROWS)], \
        ztr[:cut][_stride(cut, NGB_TUNE_ROWS)]
    Xb, zb = Xtr[cut:][_stride(nlast, NGB_VALROWS)], \
        ztr[cut:][_stride(nlast, NGB_VALROWS)]
    es = VN.fit_ngb(Xa, za, Xb, zb, n_est=NGB_ITERS, es=NGB_ES,
                    **FIXED_CFG)
    model = VN.refit_full(es, Xtr, ztr)
    names = FEATS[inst] + ['__null__']
    fi = VN.feature_importances(model, names)
    fs = fi.with_columns(
        (pl.col('importance')
         / pl.col('importance').sum().over('param').clip(1e-30))
        .alias('share'))
    for param in ('loc', 'scale'):
        sub = fs.filter(pl.col('param') == param).sort(
            'share', descending=True)
        null_sh = float(sub.filter(
            pl.col('feature') == '__null__')['share'][0])
        print(f'\n=== {inst} [{param}] '
              f'(fit {time.time() - tf:.0f}s, '
              f'val_nll={es["val_nll"]:.4f}, '
              f'best_iter={es["best_iter"]}) ===')
        for r in sub.head(25).iter_rows(named=True):
            tag = ' noisy' if r['share'] < 1.5 * null_sh else ''
            print(f'  {r["feature"]:>16s} share={r["share"]:.4f} '
                  f'vs_null={r["share"] / max(null_sh, 1e-30):.2f}{tag}')
    fi_all.append(fi.with_columns(pl.lit(inst).alias('inst')))
    print(f'[{inst}] done in {time.time() - tf:.0f}s')

if fi_all:
    out = pl.concat(fi_all)
    outp = os.environ.get('QR_FI_OUT', 'fi_nb10.parquet')
    out.write_parquet(outp)
    print('saved', outp)
