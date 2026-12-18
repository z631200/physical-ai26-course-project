"""Summarise rollout-diag.py logs: grasp, overshoot past the pink cup, recovery, release offset.

Overshoot: while the blue cup is carried (lifted, not yet released), blue x - pink x > 20 mm.
Recovered: after the first overshoot, |dx| back within 10 mm and |dy| within 20 mm while still carried
(a stricter 10 mm, so jitter around the 20 mm line does not count).
Aligned: steps carried with |dx|, |dy| <= 20 mm; min_dz_aligned = lowest blue z - pink z during them
(stacking needs 80-100 mm).
Usage: python3 overshoot.py diag1.jsonl [diag2.jsonl ...]
"""
import json, sys

TOL = 0.02


def summarise(path):
    rows = []
    for line in open(path):
        r = json.loads(line)
        if r.get('type') != 'attempt':
            continue
        tr = r.get('trace_full', [])
        lift, rel = r['lift_step'], r['release_step']
        carry = [t for t in tr if lift is not None and t[0] >= lift and (rel is None or t[0] < rel)]
        first_over = max_over = None
        recovered = False
        min_dist = None
        aligned = 0
        min_dz = None
        for t in carry:
            dx, dy = t[2][0] - t[3][0], t[2][1] - t[3][1]
            d = (dx * dx + dy * dy) ** 0.5
            min_dist = d if min_dist is None else min(min_dist, d)
            if dx > TOL:
                first_over = t[0] if first_over is None else first_over
                max_over = dx if max_over is None else max(max_over, dx)
            elif first_over is not None and abs(dx) <= 0.01 and abs(dy) <= TOL:
                recovered = True
            if abs(dx) <= TOL and abs(dy) <= TOL:
                aligned += 1
                dz = t[2][2] - t[3][2]
                min_dz = dz if min_dz is None else min(min_dz, dz)
        rel_off = None
        if rel is not None:
            ev = [e for e in r['events'] if e.get('event') == 'open' and e['step'] == rel]
            if ev:
                rel_off = ev[0]['offset']
        status = r.get('rollout_status') or ('succeeded' if r.get('eval_success') else 'timeout')
        rows.append(dict(ep=r['attempt'], status=status, grasped=lift is not None, lift=lift, release=rel,
                         first_over=first_over, max_over=max_over, recovered=recovered,
                         min_dist=min_dist, aligned=aligned, min_dz=min_dz, rel_off=rel_off, end_off=r['end']['offset']))
    return rows


def mm(v):
    return '—' if v is None else f'{1000 * v:.0f}'


for p in sys.argv[1:]:
    rows = summarise(p)
    print(f'== {p}')
    for x in rows:
        ro = '—' if x['rel_off'] is None else f"({mm(x['rel_off'][0])}, {mm(x['rel_off'][1])}, {mm(x['rel_off'][2])})"
        print(f"  ep{x['ep']}: {x['status']:9s} grasp {'Y' if x['grasped'] else 'N'} lift {x['lift']} release {x['release']} | "
              f"closest {mm(x['min_dist'])} mm | aligned {x['aligned']} steps, lowest dz {mm(x['min_dz'])} mm | overshoot {'Y' if x['first_over'] else 'N'} max {mm(x['max_over'])} mm "
              f"recovered {'Y' if x['recovered'] else 'N'} | release offset xyz mm {ro}")
    n = len(rows)
    g = sum(x['grasped'] for x in rows)
    ov = [x for x in rows if x['first_over']]
    print(f"  TOTAL: grasped {g}/{n} | overshoot {len(ov)}/{g} recovered {sum(x['recovered'] for x in ov)}/{len(ov)} | "
          f"released {sum(x['release'] is not None for x in rows if x['grasped'])}/{g} | "
          f"unreleased {sum(x['grasped'] and x['release'] is None for x in rows)} | "
          f"success {sum(x['status'] == 'succeeded' for x in rows)}/{n}")
