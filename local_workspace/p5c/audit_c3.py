"""Independent release checks on C3. No simulator or training imports."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from merge import C3, DS, FORMAL, RAW, V5, PICKS, require  # noqa: E402
from summary import measure  # noqa: E402

folder = C3 / 'merge'


def read_table(root):
    data = pq.read_table(root / 'data').sort_by([('index', 'ascending')])
    columns = {k: np.asarray(data[k].to_pylist()) for k in ('action', 'observation.state', 'episode_index')}
    bounds = np.flatnonzero(np.diff(columns.pop('episode_index'))) + 1
    return np.split(np.hstack(list(columns.values())), bounds)


def audit():
    with (folder / 'sources.csv').open() as f:
        mapping = list(csv.DictReader(f))
    require(len(mapping) == 50, 'row count')
    raw = C3 / 'datasets/local' / RAW
    a, b, c = map(read_table, (DS / V5, raw, DS / FORMAL))
    require((len(a), len(b), len(c)) == (50, 10, 50), 'episode count')
    recorded = [json.loads(s) for s in (C3 / 'diag.jsonl').read_text().splitlines()][1:]
    measurements = json.loads((C3 / 'measurements.json').read_text())
    require(len(recorded) == len(measurements) == 10, 'formal count')
    changes = []
    for j, (source, x, y) in enumerate(zip(mapping, a, c)):
        new = j + 1 in PICKS
        k = PICKS.index(j + 1) if new else j
        expected = raw if new else DS / V5
        require(
            source['source'] == str(expected.relative_to(DS.parents[2])) and int(source['source_episode']) == k,
            'source',
        )
        require(int(source['start']) == j + 1 and int(source['episode_index']) == j, 'order')
        require(np.array_equal(y, b[k] if new else x), 'unexpected change')
        if not new:
            continue
        rec = recorded[k]
        prefix = sum(rec['phase_steps'][:4]) - 5
        require(np.array_equal(y[:prefix], x[:prefix]) and len(y) > len(x), 'replacement')
        vals, _ = measure(rec)
        require(
            vals['reentered'] and not vals['reexit'] and all(vals[f'aligned_D{t}'] for t in (3, 5, 7)),
            'recovery',
        )
        m = measurements[k]['measured']
        require(m['start'] == j + 1 == rec['attempt'], 'measurement index')
        changes.append(
            {**m, 'prefix_frames': prefix, 'D5_xy_mm': vals['D_xy_mm'], 'D5_lateral_mm': vals['D_lateral_mm']}
        )
    result = dict(
        unchanged=40,
        replaced=len(changes),
        unchanged_prefix_frames=sum(m['prefix_frames'] for m in changes),
        V5_frames=sum(map(len, a)),
        C3_frames=sum(map(len, c)),
        ten_frames=sum(map(len, b)),
        extra_frames=sum(map(len, c)) - sum(map(len, a)),
        episodes_gt_1000=[m['start'] for m in changes if m['steps'] > 1000],
        max_abs_delta_vs_trial={
            k: max(abs(m['delta_vs_E69'][k]) for m in measurements) for k in measurements[0]['delta_vs_E69']
        },
    )
    for key in (
        'steps',
        'before_place_mm',
        'before_release_mm',
        'carry_min_dz_mm',
        'grip_drift_mm',
        'D5_xy_mm',
    ):
        z = [x[key] for x in changes]
        result[key] = [min(z), median(z), max(z)]
    with (folder / 'replacements.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(changes[0]))
        writer.writeheader()
        writer.writerows(changes)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == '__main__':
    audit()
