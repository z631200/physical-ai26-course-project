"""Paired descriptive measurements for the ten fixed C1 demonstrations."""

# ruff: noqa: E402  # resolve the local course and offline modules before importing
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

WS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WS / 'p5c'), str(WS / 'offline-checks')]
from p15_descent import Track, events, along_lat, aligned
from verify_trial import GROUPS, check_motion, require


def measure(r):
    log = r['sm_log']
    tr = Track([x[0] for x in log], [x[5:8] for x in log], [x[8:11] for x in log], [x[11:14] for x in log])
    lift = r['lift_step']
    place = sum(r['phase_steps'][:5])
    release = place + r['phase_steps'][5]
    uv = along_lat(tr, lift)
    values = {}
    for thr in (3, 5, 7):
        e = events(tr, lift, release, thr)
        d = e['D']
        require(d is not None, f'missing D {thr} start {r["attempt"]}')
        values[f'D{thr}'] = d
        values[f'aligned_D{thr}'] = aligned(tr.d[d])
        if thr == 5:
            values['D_along_mm'], values['D_lateral_mm'] = uv(tr.d[d])
            values['D_xy_mm'] = math.hypot(*tr.d[d][:2])
            values['reentered'] = e['B'] is not None
            values['reexit'] = bool(e['B'] and len(e['intervals']) > 1 and e['intervals'][1][1] < release - 1)
    values['place_xy_mm'] = math.dist(log[place][8:10], log[place][11:13]) * 1000
    values['release_xy_mm'] = math.dist(log[release][8:10], log[release][11:13]) * 1000
    return values, [uv(x) for x in tr.d[place - 100 : place + 31]]


def report(trial, dest):
    with (WS / 'diagnostics/cup_v5_eval.jsonl').open() as f:
        next(f)
        v5 = {r['attempt']: r for r in map(json.loads, f)}
    rows, traces = [], []
    for stage, picks in GROUPS.items():
        folder = trial / stage
        if not (folder / 'diag.jsonl').exists():
            continue
        with (folder / 'diag.jsonl').open() as f:
            next(f)
            batch = list(map(json.loads, f))
        require(tuple(r['attempt'] for r in batch) == picks[: len(batch)], 'index drift')
        if dest:
            audit = json.loads((folder / 'PASS.json').read_text())
            require(audit['status'] == 'PASS' and len(batch) == len(picks), 'audit')
        for j, r in enumerate(batch):
            i = r['attempt']
            m = check_motion(r, v5[i])
            if dest:
                require(m == audit['measurements'][j], 'stale audit')
            v, vt = measure(v5[i])
            c, ct = measure(r)
            traces.append((r['shift_mm'], vt, ct))
            rows.append({**m, **c, **{'V5_' + k: z for k, z in v.items()}})
            print(
                i,
                'peak, XY before place, XY before release, D5, reexit',
                *(round(m[k], 2) for k in ('peak_mm', 'before_place_mm', 'before_release_mm')),
                c['D5'],
                c['reexit'],
            )
    if not dest:
        return
    require(len(rows) == 10, 'incomplete pilot')
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / 'episodes.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for key in (
        'peak_mm',
        'before_place_mm',
        'before_release_mm',
        'before_place_along_mm',
        'grip_drift_mm',
        'pink_motion_mm',
        'carry_min_dz_mm',
        'D_xy_mm',
        'V5_D_xy_mm',
        'V5_place_xy_mm',
        'V5_release_xy_mm',
    ):
        x = [r[key] for r in rows]
        print(key, 'min/median/max', *(round(z, 3) for z in (min(x), median(x), max(x))))
    for key in ('reentered', 'reexit', 'aligned_D3', 'aligned_D5', 'aligned_D7', 'V5_reentered'):
        print(key, sum(r[key] for r in rows))
    for shift in (25, 40):
        part = [r for r in rows if r['shift_mm'] == shift]
        require(len(part) == 5, 'count by offset')
        for key in ('peak_mm', 'lateral_peak_step_mm', 'before_place_mm', 'before_release_mm', 'extra_steps'):
            x = [r[key] for r in part]
            print(shift, key, 'min/median/max', *(round(z, 3) for z in (min(x), median(x), max(x))))
    for k in ('place_xy_mm', 'D_xy_mm', 'release_xy_mm'):
        x = [r[k] - r['V5_' + k] for r in rows]
        print(
            k,
            'median C1, V5, paired delta, C1 larger count',
            round(median(r[k] for r in rows), 3),
            round(median(r['V5_' + k] for r in rows), 3),
            round(median(x), 3),
            sum(z > 0 for z in x),
        )
    print('max steps', max(r['steps'] for r in rows), 'saved frames', sum(r['steps'] - 5 for r in rows))
    plot(traces, dest)


def plot(traces, dest):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex=True, sharey='row')
    for col, shift in enumerate((25, 40)):
        axes[0, col].set_title(f'+{shift} mm target   /   5 paired starts', loc='left', size=12, weight='bold')
        for k in (0, 1):
            ax = axes[k, col]
            ax.axhline(0, color='#8d99a3', lw=0.75)
            ax.axvline(0, color='#415363', lw=0.9, ls='--')
            ax.grid(axis='y', color='#e3e8ed', lw=0.65)
            ax.spines[['right', 'top', 'left']].set_visible(False)
            ax.set_xlim(-100, 30)
            for n, color, title in ((1, '#7a8696', 'V5'), (2, '#007971' if col == 0 else '#a54b1e', 'C1')):
                lines = np.array([pair[n] for pair in traces if pair[0] == shift])[:, :, k]
                ax.plot(range(-100, 31), lines.T, color=color, alpha=0.30, lw=0.9)
                ax.plot(range(-100, 31), np.median(lines, axis=0), color=color, lw=2.2, label=title)
        axes[0, col].legend(loc='lower right', frameon=False, ncol=2)
        axes[1, col].set_xlabel('Steps relative to start of placement')
    axes[0, 0].set_ylabel('Along carry (mm)')
    axes[1, 0].set_ylabel('Lateral (mm)')
    fig.suptitle(
        'Blue cup relative to pink cup during recovery', fontsize=16, weight='bold', ha='left', x=0.08, y=0.975
    )
    fig.text(
        0.08,
        0.90,
        'Thin lines show each demonstration. Thick lines show the median. Dashed lines mark the first descent command.',
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(dest / 'trajectories.png', dpi=155)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('trial', type=Path)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    report(args.trial, args.out)
