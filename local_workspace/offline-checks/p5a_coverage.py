"""P5-A3 read-only coverage extras for the hybrid set vs V5 (same 50 starts).

Cells follow my_specs/object_pose.ttl (3x3 per cup; blue x 8.80-9.00, pink x 9.00-9.20, y 6.38-6.58),
taken from the first saved frame in formal_r1.json. Phase frame share uses phase_steps with the 5 skipped
recorder steps taken from phase 1. Writes experiment_records/p5/A3-coverage.json (no overwrite).
"""
import json
from collections import Counter
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
OUT = WS / 'experiment_records/p5'
BOX = {'blue': ((8.80, 9.00), (6.38, 6.58)), 'pink': ((9.00, 9.20), (6.38, 6.58))}
NAMES = ['above_blue', 'descend', 'grasp', 'lift', 'carry', 'place', 'release', 'retreat']


def cell(cup, p):
    (x0, x1), (y0, y1) = BOX[cup]
    if not (x0 <= p[0] <= x1 and y0 <= p[1] <= y1):
        return None
    f = lambda v, a, b: min(2, int((v - a) / (b - a) * 3))
    return (f(p[0], x0, x1), f(p[1], y0, y1))


def shares(phase_lists):
    tot = [0] * 8
    for ps in phase_lists:
        ps = list(ps)
        ps[0] -= 5
        tot = [t + n for t, n in zip(tot, ps)]
    s = sum(tot)
    return dict(frames=s, share={n: round(t / s, 4) for n, t in zip(NAMES, tot)})


def main():
    target = OUT / 'A3-coverage.json'
    if target.exists():
        raise SystemExit(f'Preserving existing file: {target}')
    f = json.loads((OUT / 'formal_r1.json').read_text())
    rows = []
    for p in f['pairs']:
        fs = p['first_saved']
        rows.append(dict(attempt=p['attempt'], blue=cell('blue', fs['blue']), pink=cell('pink', fs['pink']),
                         start=(tuple(round(v, 4) for v in fs['blue'][:2]), tuple(round(v, 4) for v in fs['pink'][:2]))))
    both = [r for r in rows if r['blue'] and r['pink']]
    pairs = Counter((r['blue'], r['pink']) for r in both)
    cells = {c: Counter(r[c] for r in rows if r[c]) for c in ('blue', 'pink')}
    actions = Counter(json.dumps(p['hybrid']['phase_steps']) for p in f['pairs'])
    out = dict(source='experiment_records/p5/formal_r1.json', spec='my_specs/object_pose.ttl', episodes=len(rows),
               both_in_bounds=len(both), out_of_bounds=[(r['attempt'], 'blue' if not r['blue'] else 'pink') for r in rows if not (r['blue'] and r['pink'])],
               cell_min={c: min(cells[c].get((i, j), 0) for i in range(3) for j in range(3)) for c in cells},
               cell_pairs_seen=len(pairs), cell_pairs_once=sum(v == 1 for v in pairs.values()),
               cell_pairs_twice_plus=sum(v >= 2 for v in pairs.values()), cell_pairs_possible=81,
               distinct_starts=len({r['start'] for r in rows}),
               complete_actions=sum(len(p['hybrid']['phase_steps']) == 8 and p['hybrid']['saved'] for p in f['pairs']),
               distinct_phase_timelines=len(actions),
               phase_frames=dict(hybrid=shares(p['hybrid']['phase_steps'] for p in f['pairs']),
                                 v5=shares(p['v5']['phase_steps'] for p in f['pairs'])))
    with target.open('x') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
        fh.write('\n')
    print(json.dumps({k: v for k, v in out.items()}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
