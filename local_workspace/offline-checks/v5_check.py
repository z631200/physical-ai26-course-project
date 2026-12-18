"""Check a V5 (constant-speed) test recording from its diagnostics JSONL.

usage: python v5_check.py diagnostics/v5test.jsonl [reference.jsonl]
sm_log rows: total step, phase, ref xyz, hand xyz, blue xyz, pink xyz (world, metres)
"""
import json
import sys

import numpy as np

FAST_PHASES = (0, 4)
VERT_PHASES = (1, 3, 5, 7)


def recs(path):
    for line in open(path):
        r = json.loads(line)
        if 'sm_log' in r or 'start' in r and 'attempt' in r:
            yield r


def mm(v):
    return round(float(v) * 1000, 1)


def main():
    rs = [r for r in recs(sys.argv[1]) if 'attempt' in r]
    ref = [r for r in recs(sys.argv[2]) if 'attempt' in r] if len(sys.argv) > 2 else []
    for i, r in enumerate(rs):
        L = np.array(r['sm_log'], dtype=float)
        ph, R, H, B, P = L[:, 1].astype(int), L[:, 2:5], L[:, 5:8], L[:, 8:11], L[:, 11:14]
        print(f"=== attempt {r['attempt']} label {r['label']} flags {r.get('flags')} sm {r['sm_success']} eval {r['eval_success']} steps {r['steps']}")
        if i < len(ref):
            same = all(np.allclose(r['start'][k], ref[i]['start'][k], atol=1e-4) for k in ('blue', 'pink'))
            print('  start same as reference:', same)
        print('  phase_steps', r.get('phase_steps'), 'reach', r.get('reach_steps'), 'capped', r.get('capped'), 'grip_dz', r.get('grip_dz'))
        for p in FAST_PHASES:
            idx = np.where(ph == p)[0]
            if len(idx) < 3:
                continue
            reach = r['reach_steps'][p] if p < len(r.get('reach_steps', [])) else None
            mv = idx[:reach + 1] if reach is not None else idx
            hs = np.linalg.norm(np.diff(H[mv, :2] if p == 4 else H[mv], axis=0), axis=1)
            lead = np.linalg.norm(R[mv] - H[mv], axis=1)
            mid = hs[len(hs) // 4: 3 * len(hs) // 4]
            goal = R[idx[-1]]
            d = goal - R[idx[0]]
            u = d / max(np.linalg.norm(d), 1e-9)
            # the carry is followed by a vertical place, so its overshoot is measured into it; phase 1 is
            # followed by the descent, whose vertical travel would project onto its slanted direction
            nxt = np.where((ph == p) | (ph == p + 1))[0] if p == 4 else idx
            past = (H[nxt] - goal) @ u
            settle_err = np.linalg.norm((H[idx[-1]] - goal)[:2])
            print(f'  phase {p + 1} fast: dist {mm(np.linalg.norm(d))} mm, move {len(mv)} steps, hand mid speed {mm(np.median(mid))} mm/step '
                  f'(p10 {mm(np.percentile(mid, 10))} p90 {mm(np.percentile(mid, 90))}), lead mid {mm(np.median(lead[len(lead) // 4: 3 * len(lead) // 4]))} max {mm(lead.max())}, '
                  f'max overshoot past goal {mm(past.max())}, xy err at phase end {mm(settle_err)}')
        for p in VERT_PHASES:
            idx = np.where(ph == p)[0]
            if len(idx) < 2:
                continue
            xy_drift = np.linalg.norm(H[idx, :2] - R[idx, :2], axis=1).max()
            vz = np.abs(np.diff(H[idx, 2]))
            print(f'  phase {p + 1} vertical: dz {mm(R[idx[-1], 2] - R[idx[0], 2])} mm, hand max |vz| {mm(vz.max())} mm/step, '
                  f'max hand-ref xy {mm(xy_drift)}, hand-ref z at end {mm(H[idx[-1], 2] - R[idx[-1], 2])}')
        # grasp and carry
        lift = np.where(ph == 3)[0]
        carry = np.where(ph == 4)[0]
        place = np.where(ph == 5)[0]
        table = B[0, 2] if len(B) else 0
        rest = np.median(B[np.where(ph == 1)[0], 2])
        if len(carry):
            print(f'  blue root above table during carry {mm(B[carry, 2].min() - rest)} mm; hand-blue z at carry {mm(np.median(H[carry, 2] - B[carry, 2]))} mm')
        if len(place):
            o = B[place[0], :2] - P[place[0], :2]
            print(f'  blue-pink xy at place start {mm(o[0])}, {mm(o[1])} mm')
        off = B - P
        ok = (np.abs(off[:, 0]) <= 0.02) & (np.abs(off[:, 1]) <= 0.02) & (off[:, 2] >= 0.08) & (off[:, 2] <= 0.10)
        if ok.any():
            k = int(np.argmax(ok))
            print(f'  eval success condition first met at step {int(L[k, 0])} (phase {ph[k] + 1}), xy {mm(off[k, 0])}, {mm(off[k, 1])}, dz {mm(off[k, 2])}')
        else:
            print('  eval success condition never met')
        pm = np.linalg.norm(P[-1, :2] - P[0, :2])
        print(f'  pink moved {mm(pm)} mm; final offset {[mm(v) for v in off[-1]]}')


if __name__ == '__main__':
    main()
