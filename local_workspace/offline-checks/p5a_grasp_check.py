"""A6 grasp-stage check for the A5 runs (read-only on inputs).

usage: python3 -I offline-checks/p5a_grasp_check.py <outputs/p5/a> <out.json>
From each diag.jsonl attempt: first 'close' event (step, hand minus blue-cup root in mm, finger width),
push_before_lift (blue XY moved before lift, m), min_closed_width, lift_step, label. Grouped by model and by
lifted / not lifted, medians and counts. Close events count gripper-close commands seen by the wrapper; a policy
can close more than once. Diagnostics only; the official status scores success.
"""
import json
import statistics
import sys
from pathlib import Path

root, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists():
    raise SystemExit(f'refusing to overwrite {out}')


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else 'N/A'


res, rows = {}, {}
for m in ('v5', 'hybrid'):
    att = [json.loads(l) for l in open(root/m/'diag.jsonl')][1:]
    assert len(att) == 50
    rs = []
    for a in att:
        closes = [e for e in a['events'] if e['event'] == 'close']
        c = closes[0] if closes else None
        off = [1000 * (h - b) for h, b in zip(c['hand'], c['blue'])] if c else None
        rs.append(dict(ep=a['attempt'], lifted=a['lift_step'] is not None, label=a['label'],
                       close_step=c['step'] if c else None, n_close=len(closes),
                       close_dxy_mm=round((off[0]**2 + off[1]**2) ** .5, 1) if c else None,
                       close_dz_mm=round(off[2], 1) if c else None, close_width=c['width'] if c else None,
                       push_before_lift_mm=round(1000 * a['push_before_lift'], 1) if a.get('push_before_lift')
                       is not None else None, min_closed_width=a.get('min_closed_width'),
                       lift_step=a['lift_step'], flags=a['flags']))
    rows[m] = rs
    g = {}
    for name, sub in (('all', rs), ('lifted', [r for r in rs if r['lifted']]),
                      ('not_lifted', [r for r in rs if not r['lifted']])):
        g[name] = dict(n=len(sub), closed=sum(r['close_step'] is not None for r in sub),
                       multi_close=sum(r['n_close'] > 1 for r in sub),
                       close_step=med(r['close_step'] for r in sub),
                       close_dxy_mm=med(r['close_dxy_mm'] for r in sub),
                       close_dz_mm=med(r['close_dz_mm'] for r in sub),
                       close_dxy_over10=sum((r['close_dxy_mm'] or 0) > 10 for r in sub),
                       push_before_lift_mm=med(r['push_before_lift_mm'] for r in sub),
                       pushed_flag=sum('blue_pushed_before_lift' in r['flags'] for r in sub),
                       min_closed_width=med(r['min_closed_width'] for r in sub),
                       lift_step=med(r['lift_step'] for r in sub))
    res[m] = g
paired = dict(both_lifted=0, only_v5_lifted=0, only_hybrid_lifted=0, neither_lifted=0)
for a, b in zip(rows['v5'], rows['hybrid']):
    paired[{(True, True): 'both_lifted', (True, False): 'only_v5_lifted', (False, True): 'only_hybrid_lifted',
            (False, False): 'neither_lifted'}[(a['lifted'], b['lifted'])]] += 1
out.write_text(json.dumps(dict(source=str(root), groups=res, paired_lift=paired, rows=rows), indent=1) + '\n')
print(json.dumps(dict(groups=res, paired_lift=paired), indent=1))
