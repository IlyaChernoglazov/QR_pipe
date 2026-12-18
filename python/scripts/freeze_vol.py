"""Freeze the vol model (S0) export into <store>/research/vol/frozen/<version>/."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import polars as pl

from qr_pipe.mm.config import MMConfig
from qr_pipe.mm.volfreeze import freeze


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--export', default=os.environ.get(
        'QR_VOL_EXPORT', r'C:/QR_pipe/_runs/vol_ngb'))
    ap.add_argument('--version', required=True)
    ap.add_argument('--gates', default=None, help='path to gates json')
    ap.add_argument('--out', default=None,
                    help='default: <store>/research/vol/frozen')
    ap.add_argument('--source-commit', default=None,
                    help='source commit string -> extra_meta')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    gates = (json.loads(Path(args.gates).read_text(encoding='utf-8'))
             if args.gates else None)
    extra = {'source_commit': args.source_commit} if args.source_commit else None
    out = Path(args.out) if args.out else MMConfig().store / 'research' / 'vol' / 'frozen'

    dest = freeze(Path(args.export), out, args.version, gates=gates,
                  extra_meta=extra, force=args.force)
    print(f'frozen -> {dest}')

    for p in sorted(dest.glob('*.parquet')):
        df = pl.read_parquet(p)
        if 'horizon_s' in df.columns:
            h = df['horizon_s'].drop_nulls()
            s2 = df['sigma2_trade'].drop_nulls()
            print(f'{p.name}: rows={df.height} '
                  f'horizon_s p10={h.quantile(0.1):.1f} '
                  f'p50={h.quantile(0.5):.1f} p90={h.quantile(0.9):.1f} '
                  f'sigma2_trade med={s2.median():.4f}')
        else:
            print(f'{p.name}: rows={df.height}')


if __name__ == '__main__':
    main()
