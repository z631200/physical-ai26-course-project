"""Check a V5/V6 recording from its diagnostics JSONL: phase lengths, excursions, static stretches.

usage: python v6_check.py diagnostics/<name>.jsonl [--quiet]
sm_log rows: total, phase, ref xyz, hand xyz, blue xyz, pink xyz[, finger width]
A frame is static when the reference, the hand (< 0.3 mm/step) and the fingers (< 0.2 mm/step) all stand still.
"""
import json
import sys

import numpy as np


def mm(v):
    return round(float(v) * 1000, 1)


def main():
    quiet = '--quiet' in sys.argv
    rs = [json.loads(l) for l in open(sys.argv[1])]
    rs = [r for r in rs if r.get('type') == 'attempt' and 'sm_log' in r]
    summary = []
    for r in rs:
        L = np.array(r['sm_log'], dtype=float)
        ph, R, H, B, P = L[:, 1].astype(int), L[:, 2:5], L[:, 5:8], L[:, 8:11], L[:, 11:14]
        W = L[:, 14] if L.shape[1] > 14 else np.zeros(len(L))
        dr = np.r_[1, np.linalg.norm(np.diff(R, axis=0), axis=1)]
        dh = np.r_[1, np.linalg.norm(np.diff(H, axis=0), axis=1)]
        dw = np.r_[1, np.abs(np.diff(W))]
        static = (dr < 1e-7) & (dh < 0.0003) & (dw < 0.0002)
        runs, k = [], 0
        for i, s in enumerate(static):
            if s:
                k += 1
            else:
                if k:
                    runs.append((k, int(ph[i - 1])))
                k = 0
        if k:
            runs.append((k, int(ph[-1])))
        longest = max(runs) if runs else (0, -1)
        off = B - P
        ok = (np.abs(off[:, 0]) <= 0.02) & (np.abs(off[:, 1]) <= 0.02) & (off[:, 2] >= 0.08) & (off[:, 2] <= 0.10)
        succ = int(L[np.argmax(ok), 0]) if ok.any() else None
        place = np.where(ph == ph.max() - 2)[0] if ph.max() >= 9 else np.where(ph == 5)[0]
        ps = mm(np.linalg.norm(off[place[0], :2])) if len(place) else None
        summary.append(dict(attempt=r['attempt'], label=r['label'], steps=r['steps'], success_step=succ,
                            static_total=int(static.sum()), longest_static=longest[0], longest_phase=longest[1] + 1,
                            place_start_xy=ps, perturb=r.get('perturb'), capped=r.get('capped')))
        if not quiet:
            print(f"=== attempt {r['attempt']} {r['label']} eval {r['eval_success']} steps {r['steps']} perturb {r.get('perturb')}")
            print('  phase_steps', r.get('phase_steps'), 'reach', r.get('reach_steps'), 'capped', r.get('capped'))
            print(f'  eval success first met at {succ}; place-start blue-pink xy {ps} mm; grip_dz {r.get("grip_dz")}')
            print(f'  static frames {int(static.sum())}, longest run {longest[0]} (phase {longest[1] + 1}); runs >= 5: {[x for x in runs if x[0] >= 5]}')
            if 'pink' in (r.get('perturb') or {}):
                c = np.where(ph == 5)[0]
                g = R[c[-1]]
                far = np.linalg.norm(H[c, :2] - P[c, :2] - (B[c[0], :2] * 0), axis=1)
                print(f'  carry end ref {[mm(v) for v in (g[:2] - P[c[-1], :2])]} mm from pink root; '
                      f'blue-pink xy at carry end {mm(np.linalg.norm(off[c[-1], :2]))} mm')
    if quiet or len(summary) > 3:
        a = lambda k: [s[k] for s in summary if s[k] is not None]
        for k in ('steps', 'success_step', 'static_total', 'longest_static', 'place_start_xy'):
            v = a(k)
            print(f'{k:16s} min {min(v)} med {np.median(v)} max {max(v)}')
        print('labels', {l: sum(s['label'] == l for s in summary) for l in set(s['label'] for s in summary)})
        print('with blue excursion', sum('blue' in (s['perturb'] or {}) for s in summary),
              'with pink excursion', sum('pink' in (s['perturb'] or {}) for s in summary),
              'capped', [s['attempt'] for s in summary if s['capped']])


if __name__ == '__main__':
    main()
