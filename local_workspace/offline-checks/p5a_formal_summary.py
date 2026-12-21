"""P5-A3 read-only summary of formal_r1.json: development starts (attempts 1-10) vs the other 40.

Reads experiment_records/p5/formal_r1.json, trial_r1.json and diagnostics/cup_p5a_hybrid_r1.jsonl.
Writes experiment_records/p5/A3-summary.json (refuses to overwrite) and prints a short table.
No simulator. Diagnostics only: C2, 3 mm and overshoot do not change the eval save decision.

usage (workspace root): physical-ai26-course-project/.venv/bin/python -I offline-checks/p5a_formal_summary.py
"""
import json
import statistics
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WS), str(WS / 'offline-checks')]
OUT = WS / 'experiment_records/p5'
KEYS = ('carry_peak_mm', 'before_place_mm', 'after_place_mm', 'steps', 'lift_step')


def med(xs):
    xs = [x for x in xs if x is not None]
    return None if not xs else round(statistics.median(xs), 4)


def group(pairs, label):
    n = len(pairs)
    h = [p.get('hybrid') for p in pairs]
    v = [p['v5'] for p in pairs]
    ok = [p for p, x in zip(pairs, h) if x is not None]
    g = dict(label=label, n=n, with_hybrid=len(ok),
             capped=sum(bool(x['capped']) for x in h if x), saved=sum(bool(x['saved']) for x in h if x),
             lifted=sum(bool(x['lifted']) for x in h if x),
             over_3mm=sum(bool(x['over_3mm']) for x in h if x),
             warnings=sum(bool(x['warnings']) for x in h if x),
             tail_release_eps=sum(bool(p.get('tail_releases')) for p in ok),
             tail_release_steps=sum(len(p.get('tail_releases') or []) for p in ok),
             cmd_violated=sum(bool(p.get('carry_diagnostics', {}).get('cmd_violated')) for p in ok),
             step_over=sum(p.get('carry_diagnostics', {}).get('n_step_over', 0) for p in ok),
             infeasible=sum(p.get('carry_diagnostics', {}).get('infeasible', 0) for p in ok),
             max_steps=max((x['steps'] for x in h if x), default=None),
             max_carry_phase=max((x['phase_steps'][4] for x in h if x), default=None))
    g['median'] = {k: dict(v5=med(x[k] for x in v), hybrid=med(x[k] for x in h if x)) for k in KEYS}
    g['hybrid_smaller'] = {k: sum(x[k] < y[k] for x, y in zip(h, v) if x and x[k] is not None and y[k] is not None)
                           for k in KEYS}
    g['before_place_over_3mm'] = dict(v5=sum((x['before_place_mm'] or 0) > 3 for x in v),
                                      hybrid=sum((x['before_place_mm'] or 0) > 3 for x in h if x))
    return g


def main():
    target = OUT / 'A3-summary.json'
    if target.exists():
        raise SystemExit(f'Preserving existing summary: {target}')
    f = json.loads((OUT / 'formal_r1.json').read_text())
    t = json.loads((OUT / 'trial_r1.json').read_text())
    pairs = f['pairs']
    if len(pairs) != 50:
        raise SystemExit(f'expected 50 pairs, got {len(pairs)}')
    # Same seed, starts and controller revision: development starts should repeat trial R1 exactly.
    same = []
    for a, b in zip(pairs[:10], t['pairs']):
        same.append(dict(attempt=a['attempt'], hybrid_equal=a.get('hybrid') is not None and
                         {k: v for k, v in a['hybrid'].items() if k != 'wall_seconds'} ==
                         {k: v for k, v in b['hybrid'].items() if k != 'wall_seconds'},
                         frames=[a.get('first_saved', {}).get('frames'), b.get('first_saved', {}).get('frames')]))
    rows = []
    for p in pairs:
        h = p.get('hybrid') or {}
        rows.append(dict(attempt=p['attempt'], saved=h.get('saved'), label=h.get('label'), save_reason=h.get('save_reason'),
                         steps=h.get('steps'), v5_steps=p['v5']['steps'], carry_steps=(h.get('phase_steps') or [None] * 5)[4],
                         capped=h.get('capped'), carry_peak_mm=h.get('carry_peak_mm'), v5_carry_peak_mm=p['v5']['carry_peak_mm'],
                         before_place_mm=h.get('before_place_mm'), v5_before_place_mm=p['v5']['before_place_mm'],
                         after_place_mm=h.get('after_place_mm'), v5_after_place_mm=p['v5']['after_place_mm'],
                         over_3mm=h.get('over_3mm'), warnings=h.get('warnings'),
                         tail_releases=len(p.get('tail_releases') or []), settle_step=(p.get('settle') or {}).get('settle_step'),
                         frames=(p.get('first_saved') or {}).get('frames')))
    out = dict(source=dict(formal='experiment_records/p5/formal_r1.json', trial='experiment_records/p5/trial_r1.json'),
               formal_status=f['status'], attempts=f['attempts'], saved=f['saved'], paired=f['paired'], frames=f.get('frames'),
               errors=f['errors'], dev_vs_trial_r1=same,
               groups=[group(pairs[:10], 'development 1-10'), group(pairs[10:], 'other 11-50'), group(pairs, 'all 50')],
               episodes=rows)
    with target.open('x') as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, allow_nan=False)
        fh.write('\n')
    print(target)
    print('status', f['status'], 'attempts', f['attempts'], 'saved', f['saved'], 'paired', f['paired'], 'frames', f.get('frames'))
    print('dev starts identical to trial R1:', sum(x['hybrid_equal'] for x in same), '/ 10')
    for g in out['groups']:
        print(f"{g['label']}: n={g['n']} saved={g['saved']} capped={g['capped']} over3mm(flag)={g['over_3mm']} "
              f"tail-release eps={g['tail_release_eps']} ({g['tail_release_steps']} steps) max steps={g['max_steps']} "
              f"max carry={g['max_carry_phase']} cmd_violated={g['cmd_violated']} step_over={g['step_over']} infeasible={g['infeasible']}")
        for k in KEYS:
            print(f"   {k}: median V5 {g['median'][k]['v5']} / hybrid {g['median'][k]['hybrid']}, hybrid smaller {g['hybrid_smaller'][k]}/{g['n']}")
        print(f"   before-place > 3 mm: V5 {g['before_place_over_3mm']['v5']} / hybrid {g['before_place_over_3mm']['hybrid']}")


if __name__ == '__main__':
    main()
