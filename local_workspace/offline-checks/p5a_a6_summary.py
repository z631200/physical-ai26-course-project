"""A6 failure-stage and coverage tables from the p5_check output (read-only on inputs).

usage: python -I offline-checks/p5a_a6_summary.py <analysis dir> <out.json> <out.png>
Reads <analysis dir>/episodes.csv and summary.json written by p5_check.py --stage a. Writes a new JSON
and figure (refuses to overwrite). Definitions follow P1.5 / P4 (p3c_check.analyse):
  exclusive    not lifted / lifted, never aligned / aligned, failed / success (official status scores)
  D_class      descent onset at 5 mm; 3 and 7 mm sensitivity in D_class_3_5_7
  timeout      every failure ends at the 1200-step limit (checked)
  realigned    flag 'realigned during descent'
  tipped       diagnostic flag 'blue_tipped' (blue cup tipped over)
  slip         hold_peak_rel_xy_from_min_mm (hand vs blue cup XY change after closest approach), median and
               count above 5 mm; diagnostic only, rotation not measured
  unobserved   terminal frame missing in the diagnostics (official status still scores)
"""
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

src, out_json, out_png = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
for p in (out_json, out_png):
    if p.exists():
        raise SystemExit(f'refusing to overwrite {p}')
rows = list(csv.DictReader(open(src/'episodes.csv')))
summ = json.loads((src/'summary.json').read_text())
J = lambda v: json.loads(v) if v not in ('', None) else None
num = lambda v: float(v) if v not in ('', None) else None
models = list(dict.fromkeys(r['model'] for r in rows))
assert all(sum(r['model'] == m for r in rows) == 50 for m in models)


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 2) if xs else 'N/A'


def rate(rs):
    s = sum(r['status'] == 'succeeded' for r in rs)
    return dict(successes=s, n=len(rs)) if rs else 'N/A'


out = dict(source=str(src), seed=summ['seed'], comparison=summ['comparison'], models={})
for m in models:
    rs = [r for r in rows if r['model'] == m]
    fail = [r for r in rs if r['status'] != 'succeeded']
    assert all(r['steps'] == '1200' for r in fail), 'non-timeout failure'
    af = [r for r in rs if r['exclusive'] == 'aligned, failed']
    al = [r for r in rs if r['A']]
    slip = lambda g: [num(r.get('hold_peak_rel_xy_from_min_mm')) for r in g]
    out['models'][m] = dict(
        overall=rate(rs), wilson95=summ['models'][m]['overall']['wilson95'], meets_team_target_50pct=
        sum(r['status'] == 'succeeded' for r in rs) / 50 >= .5,
        exclusive=Counter(r['exclusive'] for r in rs), label=Counter(r['label'] for r in rs),
        timeouts=len(fail), funnel=dict(lifted=sum(bool(r['lift']) for r in rs), aligned=len(al),
                                       D=sum(bool(r['D']) for r in rs), Z=sum(bool(r['Z']) for r in rs),
                                       R=sum(bool(r['R']) for r in rs)),
        success_after_aligned=rate(al),
        D_class_aligned_failed={str(t): Counter(J(r['D_class_3_5_7'])[i] for r in af)
                                for i, t in enumerate((3, 5, 7))},
        D_class_success=Counter(r['D_class'] for r in rs if r['status'] == 'succeeded'),
        D_uncertain=sum(r['D_uncertain'] == 'True' for r in rs),
        realigned_during_descent=dict(all=sum('realigned during descent' in J(r['flags']) for r in rs),
                                      success=sum('realigned during descent' in J(r['flags']) for r in rs
                                                  if r['status'] == 'succeeded')),
        entered_band_after_open=sum('entered band after open cmd' in J(r['flags']) for r in rs),
        tipped=dict(all=sum('blue_tipped' in J(r['diag_flags']) for r in rs),
                    aligned_failed=sum('blue_tipped' in J(r['diag_flags']) for r in af)),
        pushed_before_lift=sum('blue_pushed_before_lift' in J(r['diag_flags']) for r in rs),
        slip_mm=dict(median_success=med(slip([r for r in rs if r['status'] == 'succeeded'])),
                     median_aligned_failed=med(slip(af)),
                     over5_aligned_failed=sum((x or 0) > 5 for x in slip(af)),
                     over5_success=sum((x or 0) > 5 for x in slip([r for r in rs if r['status'] == 'succeeded']))),
        unobserved=Counter(u for r in rs for u in J(r['unobserved'])),
        min_dz_aligned_failed_median=med(num(r['min_dz_while_aligned']) for r in af),
        coverage={k: {v: rate([r for r in rs if r[k] == v]) for v in ('True', 'False', '')}
                  for k in ('in_distribution', 'pair_seen_own')},
        out_of_bounds_eps=[int(r['ep']) for r in rs if r['in_distribution'] != 'True'])
# paired cells split by own-training-pair seen/unseen (same 50 starts in both stores)
eps = sorted(set(range(50)) - set(summ['unmatched']))
by = {(r['model'], int(r['ep'])): r for r in rows}
cand = [m for m in models if m != 'v5'][0]
split = {}
for key in ('True', 'False', ''):
    e = [x for x in eps if by[('v5', x)]['pair_seen_own'] == key]
    if key and any(by[(cand, x)]['pair_seen_own'] != key for x in e):
        split['pair_seen_mismatch'] = True
    c = Counter((by[('v5', x)]['status'] == 'succeeded', by[(cand, x)]['status'] == 'succeeded') for x in e)
    split[key or 'None'] = dict(n=len(e), both=c[(True, True)], only_v5=c[(True, False)],
                                only_candidate=c[(False, True)], neither=c[(False, False)])
out['paired_by_pair_seen'] = split
out['matched_eps'] = eps
out_json.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
cats = ['success', 'aligned, failed', 'lifted, never aligned', 'not lifted']
colors = ['#2a9d8f', '#e9c46a', '#f4a261', '#9aa0a6']
labels = {'v5': 'V5 056170', cand: 'Hybrid R1 056170'}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[3, 2]))
for i, m in enumerate(models):
    left = 0
    for c, col in zip(cats, colors):
        n = out['models'][m]['exclusive'].get(c, 0)
        a1.barh(i, n, left=left, color=col, label=c if i == 0 else None, edgecolor='white')
        if n:
            a1.text(left + n / 2, i, str(n), ha='center', va='center', fontsize=10)
        left += n
a1.set_yticks(range(len(models)), [labels[m] for m in models])
a1.set_xlim(0, 50)
a1.set_xlabel(f"episodes (seed {summ['seed']}, 50 per model)")
a1.legend(ncol=4, fontsize=8, loc='upper center', bbox_to_anchor=(.5, 1.18), frameon=False)
a1.invert_yaxis()
cmp = summ['comparison']
cells = [[cmp['both'], cmp[f'only_{cand}']], [cmp['only_v5'], cmp['neither']]]  # rows hybrid, cols V5
a2.imshow([[0, 1], [1, 0]], cmap='Greys', vmin=0, vmax=4)
for (y, x), v in [((y, x), cells[y][x]) for y in range(2) for x in range(2)]:
    a2.text(x, y, str(v), ha='center', va='center', fontsize=16)
a2.set_xticks([0, 1], ['V5 success', 'V5 fail'])
a2.set_yticks([0, 1], ['Hybrid success', 'Hybrid fail'])
a2.set_title(f"matched {cmp['matched']}, diff {cmp['difference']:+.2f}, McNemar p={cmp['mcnemar_two_sided']:.3g}"
             if cmp['mcnemar_two_sided'] is not None else f"matched {cmp['matched']}, no discordant pairs",
             fontsize=9)
fig.tight_layout()
fig.savefig(out_png, dpi=150)
print(json.dumps({m: dict(out['models'][m]['overall'], exclusive=out['models'][m]['exclusive']) for m in models}))
print(out['comparison'])
