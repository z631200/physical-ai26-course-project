"""Offline analysis of the steady hand offset (hand - reference) seen when the V7.1 carry ends.

usage (repo dir): .venv/bin/python -I ../offline-checks/v71_bias_analysis.py
Data (existing recordings only, no simulation): diagnostics/cup_v5_eval.jsonl (50 episodes, fixed holds),
v7trial_seed505.jsonl (V7.0) and v71trial_seed505.jsonl (V7.1), 3 episodes each. sm_log rows:
total, phase, ref xyz, hand xyz (read before the command), blue xyz, pink xyz[, width].

Static window: rows where the reference moved < 0.02 mm since the previous row (the goal of V5 phase 1 and
V7 phase 1 follows the settling cup, so an exact zero is too strict). The plateau is the mean of the last
PLATEAU rows of a window; persistence compares the first and the last PLATEAU rows of a window and fits
a slope over the window.

Questions (user, 2026-12-16):
  1. does the XY and Z offset persist after the hand stopped?
  2. does it depend on the carry direction and on the arm reach?
  3. empty versus holding the cup
  4. does the cup's error agree with the hand's?
Robot base (9.0, 6.0, 0.9) from the rollout log header. Radial = from the base towards the hand.
Correlation only: a controlled experiment is needed to show that the load causes it.
"""
import json
import math
import os
import statistics as st

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DIAG = os.path.join(HERE, '..', 'diagnostics')
BASE = np.array([9.0, 6.0, 0.9])
PLATEAU = 10
REF_STILL = 2e-5            # m per step

# phase -> (name, holding the cup?) per state machine version
V5_PHASES = {0: ('above blue (end)', False), 1: ('descend end', False), 2: ('grasp hold', None),
             3: ('lift end', True), 4: ('carry end', True), 5: ('place end', True), 6: ('release hold', False),
             7: ('retreat end', False)}
V7_PHASES = {0: ('above blue (end)', False), 1: ('descend end', False), 2: ('grasp', None), 3: ('lift end', True),
             4: ('carry end', True), 5: ('place end', True), 6: ('release', False), 7: ('retreat end', False)}


def load(name):
    path = os.path.join(DIAG, name)
    return [r for r in (json.loads(l) for l in open(path)) if r.get('type') == 'attempt' and r.get('sm_log')]


def windows(log):
    """Per phase: indices of the trailing static rows (reference still), longest run at the phase end."""
    out = {}
    L = np.array([x[:14] for x in log], dtype=float)
    for ph in sorted(set(L[:, 1].astype(int))):
        idx = np.where(L[:, 1] == ph)[0]
        run = []
        for i in idx[::-1]:
            if i == 0 or np.linalg.norm(L[i, 2:5] - L[i - 1, 2:5]) >= REF_STILL:
                break
            run.append(i)
        out[ph] = (L, sorted(run))
    return out


def offset_stats(L, run):
    off = (L[run, 5:8] - L[run, 2:5]) * 1000                    # hand - reference, mm
    hand = L[run, 5:8]
    speed = np.r_[np.nan, np.linalg.norm(np.diff(hand, axis=0), axis=1) * 1000]
    k = min(PLATEAU, len(run))
    t = np.arange(len(run))
    slope = np.polyfit(t, off, 1)[0] if len(run) >= 5 else np.full(3, np.nan)    # mm per step, per axis
    return dict(n=len(run), plateau=off[-k:].mean(0), early=off[:k].mean(0), slope=slope,
                end_speed=float(np.nanmean(speed[-k:])) if len(run) > 1 else float('nan'),
                hand=L[run[-1], 5:8], ref=L[run[-1], 2:5], blue=L[run[-1], 8:11], pink=L[run[-1], 11:14])


def radial(off_xy, hand):
    r = hand[:2] - BASE[:2]
    r = r / np.linalg.norm(r)
    return float(off_xy @ r), float(off_xy @ np.array([-r[1], r[0]]))


def fmt(v, nd=2):
    return ' '.join(f'{x:+.{nd}f}' for x in v)


def summarise(name, recs, phases):
    print(f'\n=== {name}: {len(recs)} episodes ===')
    data = {}
    for r in recs:
        for ph, (L, run) in windows(r['sm_log']).items():
            if len(run) >= 3:
                data.setdefault(ph, []).append((r, offset_stats(L, run)))
    print('Q1/Q3 plateau of hand - reference (mm, world x y z), per phase: median [min..max] over episodes;'
          ' window length; end speed (mm/step); drift = last - first plateau; slope (mm per 100 steps)')
    for ph, rows in sorted(data.items()):
        pl = np.array([s['plateau'] for _, s in rows])
        dr = np.array([s['plateau'] - s['early'] for _, s in rows])
        sl = np.array([s['slope'] for _, s in rows]) * 100
        n = [s['n'] for _, s in rows]
        load = phases.get(ph, ('?', None))[1]
        print(f'  {phases.get(ph, (str(ph),))[0]:<17} cup {"held" if load else "free" if load is False else "closing"}'
              f'  n={len(rows):2d}  window {min(n)}-{max(n)}  plateau {fmt(np.median(pl, 0))}'
              f'  [x {pl[:, 0].min():+.1f}..{pl[:, 0].max():+.1f}, y {pl[:, 1].min():+.1f}..{pl[:, 1].max():+.1f},'
              f' z {pl[:, 2].min():+.1f}..{pl[:, 2].max():+.1f}]  |xy| {np.median(np.linalg.norm(pl[:, :2], axis=1)):.2f}'
              f'  end speed {np.median([s["end_speed"] for _, s in rows]):.3f}  drift {fmt(np.median(dr, 0))}'
              f'  slope {fmt(np.median(sl, 0))}')
    return data


def direction_reach(name, data, carry_ph, lift_ph):
    """Q2: carry end plateau against carry direction and arm reach; lift end as a same-load reference."""
    rows = data.get(carry_ph, [])
    if len(rows) < 3:
        return
    print(f'\nQ2 {name}: carry end plateau against direction and reach (n={len(rows)})')
    feats, offs = [], []
    for r, s in rows:
        log = np.array([x[:14] for x in r['sm_log']], dtype=float)
        c = log[log[:, 1] == carry_ph]
        d = c[-1, 2:4] - c[0, 2:4]
        ang = math.degrees(math.atan2(d[1], d[0]))
        reach = float(np.linalg.norm(s['hand'][:2] - BASE[:2]))
        rad, tan = radial(s['plateau'][:2], s['hand'])
        along = float(s['plateau'][:2] @ (d / np.linalg.norm(d)))
        lateral = float(s['plateau'][:2] @ np.array([-d[1], d[0]]) / np.linalg.norm(d))
        feats.append((ang, float(np.linalg.norm(d)) * 1000, reach * 1000, s['hand'][0], s['hand'][1]))
        offs.append((*s['plateau'], rad, tan, along, lateral))
    F, O = np.array(feats), np.array(offs)
    names_f = ['carry angle (deg)', 'carry length (mm)', 'reach (mm)', 'hand x', 'hand y']
    names_o = ['dx', 'dy', 'dz', 'radial', 'tangential', 'along carry', 'across carry']
    print('   ranges: ' + ', '.join(f'{n} {F[:, i].min():.1f}..{F[:, i].max():.1f}' for i, n in enumerate(names_f[:3])))
    print('   offset components (mm): ' + ', '.join(f'{n} median {np.median(O[:, i]):+.2f} [{O[:, i].min():+.1f}..{O[:, i].max():+.1f}]'
                                              for i, n in enumerate(names_o)))
    print('   Pearson r (offset vs feature):')
    for j, n in enumerate(names_o):
        cs = [np.corrcoef(F[:, i], O[:, j])[0, 1] for i in range(len(names_f))]
        print(f'     {n:<13} ' + '  '.join(f'{names_f[i].split(" (")[0]} {c:+.2f}' for i, c in enumerate(cs)))
    # how much of the offset a fixed world vector explains, versus a radial (towards base) model
    world = np.median(O[:, :2], 0)
    res_world = np.linalg.norm(O[:, :2] - world, axis=1)
    print(f'   a fixed world offset {fmt(world)} leaves residual |xy| median {np.median(res_world):.2f} mm '
          f'(offset |xy| median {np.median(np.linalg.norm(O[:, :2], axis=1)):.2f})')
    A = np.c_[F[:, 2] / 1000, np.ones(len(F))]
    for j, n in ((3, 'radial'), (2, 'dz')):
        coef = np.linalg.lstsq(A, O[:, j], rcond=None)[0]
        pred = A @ coef
        r2 = 1 - ((O[:, j] - pred) ** 2).sum() / ((O[:, j] - O[:, j].mean()) ** 2).sum()
        print(f'   {n} = {coef[0]:+.2f} mm per m of reach {coef[1]:+.2f}  (R^2 {r2:.2f})')


def lift_vs_carry(name, data, lift_ph, carry_ph):
    """Q3: same cup held, same travel height; lift end (above the blue cup) versus carry end (above pink)."""
    lr = {id(r): s for r, s in data.get(lift_ph, [])}
    cr = {id(r): s for r, s in data.get(carry_ph, [])}
    both = sorted(set(lr) & set(cr))
    if not both:
        return
    dl = np.array([lr[a]['plateau'] for a in both])
    dc = np.array([cr[a]['plateau'] for a in both])
    reach_l = np.array([np.linalg.norm(lr[a]['hand'][:2] - BASE[:2]) for a in both]) * 1000
    reach_c = np.array([np.linalg.norm(cr[a]['hand'][:2] - BASE[:2]) for a in both]) * 1000
    hz = np.array([[lr[a]['hand'][2], cr[a]['hand'][2]] for a in both]) * 1000
    print(f'\nQ3 {name}: cup held at travel height, lift end vs carry end (paired, n={len(both)})')
    print(f'   lift end plateau median {fmt(np.median(dl, 0))} mm, reach median {np.median(reach_l):.0f} mm, hand z {np.median(hz[:, 0]):.0f}')
    print(f'   carry end plateau median {fmt(np.median(dc, 0))} mm, reach median {np.median(reach_c):.0f} mm, hand z {np.median(hz[:, 1]):.0f}')
    d = dc - dl
    print(f'   carry - lift median {fmt(np.median(d, 0))} mm; reach change {np.median(reach_c - reach_l):+.0f} mm')
    dr = reach_c - reach_l
    for j, n in enumerate('xyz'):
        print(f'   Pearson r(reach change, d{n} change) {np.corrcoef(dr, d[:, j])[0, 1]:+.2f}', end='')
    print()


def cup_vs_hand(name, recs, carry_ph):
    """Q4: at the carry end, the cup's error to its target (the pink cup) against the hand's to the reference."""
    print(f'\nQ4 {name}: cup error (blue - pink) vs hand error (hand - reference) at the carry end, mm')
    rows = []
    for r in recs:
        L, run = windows(r['sm_log'])[carry_ph]
        if not run:
            continue
        c = np.where(L[:, 1] == carry_ph)[0]
        start, end = c[0], run[-1]
        hand_err = (L[end, 5:8] - L[end, 2:5]) * 1000
        cup_err = (L[end, 8:10] - L[end, 11:13]) * 1000
        grip0 = (L[start, 8:11] - L[start, 5:8]) * 1000           # cup relative to hand when the carry starts
        grip1 = (L[end, 8:11] - L[end, 5:8]) * 1000
        rows.append((hand_err, cup_err, grip1 - grip0))
    if not rows:
        return
    H = np.array([x[0] for x in rows])
    C = np.array([x[1] for x in rows])
    G = np.array([x[2] for x in rows])
    res = C - (H[:, :2] + G[:, :2])
    print(f'   hand xy median {fmt(np.median(H[:, :2], 0))}, cup xy median {fmt(np.median(C, 0))}, '
          f'cup-in-hand change during carry median {fmt(np.median(G, 0))}')
    print(f'   cup - (hand + grip change) residual |xy| median {np.median(np.linalg.norm(res, axis=1)):.3f} mm, max '
          f'{np.linalg.norm(res, axis=1).max():.3f} (should be ~0: the carry target compensates the grip offset at the start)')
    print('   Pearson r(hand, cup): ' + ', '.join(f'{a} {np.corrcoef(H[:, i], C[:, i])[0, 1]:+.2f}' for i, a in enumerate('xy')))
    if len(rows) <= 6:
        for h, c, g in rows:
            print(f'     hand {fmt(h)} | cup {fmt(c)} | grip change {fmt(g)}')


def v71_long_window():
    """Q1 detail: the V7.1 episode whose carry ran 124 static steps (cap)."""
    recs = load('v71trial_seed505.jsonl')
    print('\nQ1 detail: V7.1 attempt 1, carry, hand - reference every 20 static steps (mm, post-step log)')
    r = recs[0]
    P = np.array([x[:14] for x in r['sm_post_log']], dtype=float)
    c = np.where(P[:, 1] == 4)[0]
    still = [i for i in c[1:] if np.linalg.norm(P[i, 2:5] - P[i - 1, 2:5]) < REF_STILL]
    for k in range(0, len(still), 20):
        i = still[k]
        print(f'     static step {k:3d}: {fmt((P[i, 5:8] - P[i, 2:5]) * 1000)}')
    i = still[-1]
    print(f'     static step {len(still) - 1:3d}: {fmt((P[i, 5:8] - P[i, 2:5]) * 1000)}')


def main():
    v5 = load('cup_v5_eval.jsonl')
    d5 = summarise('V5 formal recording (fixed holds)', v5, V5_PHASES)
    v70 = load('v7trial_seed505.jsonl')
    v71 = load('v71trial_seed505.jsonl')
    d7 = summarise('V7.0 + V7.1 trials (state-based ends)', v70 + v71, V7_PHASES)
    v71_long_window()
    direction_reach('V5', d5, 4, 3)
    lift_vs_carry('V5', d5, 3, 4)
    lift_vs_carry('V7.0+V7.1', d7, 3, 4)
    cup_vs_hand('V5', v5, 4)
    cup_vs_hand('V7.0+V7.1', v70 + v71, 4)


if __name__ == '__main__':
    main()
