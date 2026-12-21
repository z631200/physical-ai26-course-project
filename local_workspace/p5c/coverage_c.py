"""Extra descriptive checks for a merged C2 rehearsal or a formal C3 build."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / 'offline-checks'))
from p5a_coverage import cell, shares  # noqa: E402


def report(folder, root):
    with (folder / 'sources.csv').open() as f:
        rows = list(csv.DictReader(f))
    meta = pq.read_table(root / 'meta/episodes').sort_by([('episode_index', 'ascending')]).to_pylist()
    t = pq.read_table(root / 'data').sort_by([('index', 'ascending')])
    cells = {k: Counter() for k in ('blue', 'pink')}
    pairs = Counter()
    starts = set()
    actions = set()
    phases = []
    outside = []
    for i, r in enumerate(rows):
        source = WS / r['source']
        diag = (
            WS / 'diagnostics/cup_v5_eval.jsonl'
            if source.name == 'cup_v5_eval'
            else source.parents[2] / 'diag.jsonl'
        )
        with diag.open() as f:
            next(f)
            item = json.loads(f.readlines()[int(r['source_episode'])])
        a, b = int(r['output_from']), int(r['output_to'])
        if item['attempt'] != i + 1 or meta[i]['length'] != b - a or len(item['phase_steps']) != 8:
            raise ValueError(i)
        phases.append(item['phase_steps'])
        actions.add(tuple(map(tuple, t['action'].slice(a, b - a).to_pylist())))
        xy = [t['object_position.' + k + '_cup'][a].as_py()[:2] for k in cells]
        starts.add(tuple(sum(xy, [])))
        cp = tuple(cell(k, x) for k, x in zip(cells, xy))
        for k, c in zip(cells, cp):
            if c is None:
                outside.append([i, k])
            else:
                cells[k][c] += 1
        if None not in cp:
            pairs[cp] += 1
    if len(starts) != 50 or len(actions) != 50 or shares(phases)['frames'] != len(t):
        raise ValueError('duplicate or missing data')
    print(
        json.dumps(
            dict(
                unique_starts=len(starts),
                unique_actions=len(actions),
                out_of_bounds_zero_based=outside,
                cells={k: len(c) for k, c in cells.items()},
                minimum={k: min(c.values()) for k, c in cells.items()},
                both_in_bounds=sum(pairs.values()),
                pairs_once=sum(n == 1 for n in pairs.values()),
                pairs_repeated=sum(n > 1 for n in pairs.values()),
                phases=shares(phases),
            ),
            indent=2,
        )
    )


if __name__ == '__main__':
    report(Path(sys.argv[1]), Path(sys.argv[2]))
