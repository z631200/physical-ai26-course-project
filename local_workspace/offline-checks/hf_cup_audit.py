"""Recompute the 2026-12-20 descriptive comparison. No simulation, training or video downloads."""
import argparse
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'physical-ai26-course-project'
OUT = ROOT / 'experiment_records/hf_20261220'
sys.path.insert(0, str(REPO / 'packages/data_verification/src'))
from data_verification.grid import lattice_index

BLUE, PINK = ('object_position.' + k + '_cup' for k in ('blue', 'pink'))
LIGHT = 'lighting.rect_light'
COLS = ['episode_index', 'frame_index', 'action', BLUE, PINK, LIGHT]


def cell(xy, bounds):
    ij = tuple(lattice_index(Decimal(str(v)), Decimal(lo), Decimal(hi), 3)
               for v, (lo, hi) in zip(xy, bounds))
    return 3 * ij[0] + ij[1] if all(0 <= i < 3 for i in ij) else -1


def read_public(row, cache, fetch):
    result = []
    for f in row['files']:
        path = cache / row['id'].replace('/', '__') / f['path']
        if not path.exists() and fetch:
            path.parent.mkdir(parents=True, exist_ok=True)
            url = "https://huggingface.co/datasets/{id}/resolve/{sha}/".format(**row) + f['path']
            tmp = path.with_suffix('.part')
            with urlopen(url, timeout=120) as response, tmp.open('wb') as dest:
                shutil.copyfileobj(response, dest)
            if sha256(tmp.read_bytes()).hexdigest() != f['sha256']:
                raise ValueError(tmp)
            tmp.replace(path)
        if path.stat().st_size != f['size'] or sha256(path.read_bytes()).hexdigest() != f['sha256']:
            raise ValueError(path)
        result.append(path)
    return result


def measure(paths, n, frames):
    t = pq.read_table(paths, columns=COLS)
    ep, fr = [t[k].to_numpy() for k in COLS[:2]]
    order = np.lexsort((fr, ep))
    ep, fr = ep[order], fr[order]
    start = np.flatnonzero(np.r_[True, ep[1:] != ep[:-1]])
    end = np.r_[start[1:], len(ep)]
    if len(start) != n or len(ep) != frames or not np.array_equal(fr, np.arange(frames)-np.repeat(start, end-start)):
        raise ValueError('episode count, frames or indices')
    def arr(k, width):
        a = t[k].combine_chunks().values.to_numpy().reshape(frames, width)[order]
        if not np.isfinite(a).all():
            raise ValueError(k)
        return a
    a, b, p, l = (arr(k, w) for k, w in zip(COLS[2:], (8, 3, 3, 2)))
    y = ('6.38', '6.58')
    cells = [[cell(pos, bounds) for pos in data[start]] for data, bounds in (
        (b, [('8.8', '9'), y]), (p, [('9', '9.2'), y]), (l, [('2500', '8000'), ('3000', '6500')]))]
    hist = [[c.count(i) for i in range(9)] for c in cells]
    pairs = [(i, j) for i, j in zip(*cells[:2]) if min(i, j) >= 0]
    delta = b[end-1] - p[end-1]
    final = (np.abs(delta[:, :2]) <= .02).all(1) & (delta[:, 2] >= .08) & (delta[:, 2] <= .10)
    hashes, closes, openings, tails = set(), [], [], []
    for s, e in zip(start, end):
        hashes.add(sha256(a[s:e].astype('<f4').tobytes()).digest())
        g = a[s:e, 7]
        close = np.flatnonzero(g < 0)
        if close.size:
            closes.append(close[0]+1)
            opened = np.flatnonzero(g[close[0]:] > 0)
            if opened.size:
                at = close[0]+opened[0]+1
                openings.append(at)
                tails.append(e-s-at)
    xy = np.column_stack((b[start,:2], p[start,:2])).astype(float)
    med = lambda v: float(np.median(v)) if len(v) else None
    return dict(episodes=n, frames=frames, unique_xy_mm=len(np.unique(np.rint(xy*1000), axis=0)),
                distinct_actions=len(hashes), in_xy=len(pairs), pairs=len(set(pairs)),
                repeated_pairs=sum(v>=2 for v in Counter(pairs).values()), bins=hist,
                min_per_cup=[min(v) for v in hist[:2]], light_cells_ge2=sum(v>=2 for v in hist[2]),
                light_in=sum(hist[2]), length_quantiles=np.percentile(end-start,[0,25,50,75,100]).tolist(),
                first_close=med(closes), closed=len(closes), first_reopen=med(openings),
                reopened=len(openings), after_open=med(tails), last_xyz=int(final.sum())), hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('/tmp/phyai-hf-dec20'))
    parser.add_argument('--fetch', action='store_true', help='retrieve missing pinned public Parquet files')
    parser.add_argument('--output', type=Path, default=OUT/'comparison.json')
    args = parser.parse_args()
    rows = json.loads((OUT/'inventory.json').read_text())
    eligible = [r for r in rows if r['status']=='matched']
    sizes = [r['episodes'] for r in eligible]
    print('repos, owners, min/Q1/median/Q3/max, <=50, >=100', len(sizes),
          len({r['id'].split('/')[0] for r in eligible}), np.percentile(sizes,[0,25,50,75,100]),
          sum(x<=50 for x in sizes),sum(x>=100 for x in sizes))
    results, hashes = {}, {}
    for r in rows:
        if 'files' in r:
            paths = read_public(r, args.cache, args.fetch)
            results[r['id']], hashes[r['id']] = measure(paths, r['episodes'], r['frames'])
    for name in ('cup_a','cup_v3_eval','cup_v5_eval','cup_v78_c2_act'):
        d = REPO/'datasets/local'/name
        info = json.loads((d/'meta/info.json').read_text())
        results[name], _ = measure(sorted((d/'data').glob('*/*.parquet')), info['total_episodes'], info['total_frames'])
    overlap = [(a,b,len(hashes[a]&hashes[b])) for a in hashes for b in hashes if a<b and hashes[a]&hashes[b]]
    args.output.write_text(json.dumps(dict(metrics=results,shared_distinct_actions=overlap),indent=2)+'\n')
    for k,r in results.items():
        print(k, *[r[f] for f in 'episodes unique_xy_mm distinct_actions in_xy pairs repeated_pairs min_per_cup light_cells_ge2'.split()],
              r['length_quantiles'][2],r['first_close'],r['first_reopen'],r['after_open'],r['last_xyz'])
    print('overlaps',len(overlap))


if __name__ == '__main__':
    main()
