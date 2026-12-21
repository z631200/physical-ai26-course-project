"""Fail closed on recording, pairing, motion, or physical recovery errors."""

# ruff: noqa: E402  # resolve the local course and offline modules before importing
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

WS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WS / 'p5c'), str(WS / 'offline-checks')]
from p5a_check import baseline, match_pair, require, DS, V5
from p5a_dataset import inspect_data, CAMS
from record_trial import GROUPS


def check_motion(r, v):
    i = r['attempt']
    shift = {1: 25, 6: 40}[i % 10]
    require(r['sm'] == 'p5c' and r['type'] == 'attempt' and r['attempt'] == v['attempt'], f'identity {i}')
    require(r['shift_mm'] == shift, f'wrong direction {i}')
    require(
        r['saved_this']
        and r['eval_success']
        and r['sm_success']
        and r['label'] == 'success'
        and not r['flags']
        and r['lost_step'] is None
        and r['lift_step']
        and r['release_step'],
        f'status {i}',
    )
    steps = r['phase_steps']
    require(
        len(steps) == 8
        and not r['capped']
        and max(steps) < 400
        and sum(steps) == len(r['sm_log']) == r['steps'] <= 1200,
        f'step budget {i}',
    )
    start = sum(steps[:4])
    require(r['sm_log'][:start] == v['sm_log'][:start] and steps[:4] == v['phase_steps'][:4], f'prefix {i}')
    log = np.asarray(r['sm_log'])
    require(
        np.array_equal(log[:, 0], np.arange(len(log)))
        and np.array_equal(log[:, 1], np.repeat(np.arange(8), steps)),
        f'continuous phases {i}',
    )
    a, b = r['arrivals']
    ref = np.asarray(r['sm_log'])[start : start + steps[4], 2:5] * 1000
    require(b - a == 10 + int(np.ceil(shift / 1.8)) and len(ref) == b + 41, f'timing {i}')
    require(
        np.all(ref[a : a + 11] == ref[a])
        and np.all(ref[b:] == ref[b])
        and np.ptp(ref[:, 2]) == 0
        and np.max(np.linalg.norm(np.diff(ref, axis=0), axis=1)) < 1.82,
        f'hold {i}',
    )
    require(
        np.all(log[start + steps[4] :, 2:4] == log[start + b, 2:4])
        and np.array_equal(log[start + b, 2:5], v['sm_log'][start + v['phase_steps'][4] - 1][2:5]),
        f'original target {i}',
    )
    axis = ref[b, :2] - np.array(r['sm_log'][start - 1][2:4]) * 1000
    axis /= np.linalg.norm(axis)
    along = (ref[:, :2] - ref[b, :2]) @ axis
    require(
        abs(along[a] - shift) < 0.02
        and np.min(np.diff(along[: a + 1])) > 0
        and np.max(np.diff(along[a + 10 : b + 1])) < 0,
        f'waypoints {i}',
    )
    post = r['post']
    require(
        [row[0] for row in post] == list(range(start + 1, start + 1 + sum(steps[4:7])))
        and [row[1] for row in post] == np.repeat([4, 5, 6], steps[4:7]).tolist(),
        f'trace {i}',
    )
    # Measure the cup, independently of the commanded hand target.
    lift = r['sm_log'][r['lift_step']]
    u = np.subtract(lift[11:13], lift[8:10])
    u /= np.linalg.norm(u)

    def series(key):
        return np.asarray([s[key] for _, _, s in post]) * 1000

    blue, pink, hand = [series(key) for key in ('blue', 'pink', 'hand')]
    off = blue - pink
    proj = off[:, :2] @ u
    lat = off[:, :2] @ [-u[1], u[0]]
    xy = np.linalg.norm(off[:, :2], axis=1)
    inside = np.max(np.abs(off[:, :2]), axis=1) <= 20
    place = steps[4] - 1
    release = place + steps[5]
    peak = int(np.argmax(proj[: place + 1]))
    recovered = np.flatnonzero(inside[peak : place + 1])
    require(proj[peak] > 20 and not inside[peak] and len(recovered), f'no physical excursion/recovery {i}')
    back = peak + int(recovered[0])
    require(inside[:peak].any(), f'no first alignment {i}')
    require(inside[back:].all(), f'drift after recovery {i}')
    # Episode logs represent pre-step state. Compare with preceding post-step data.
    for series_xyz, col in ((blue, 8), (pink, 11), (hand, 5)):
        require(
            np.allclose(
                series_xyz, log[start + 1 : start + 1 + len(post), col : col + 3] * 1000, rtol=0, atol=0.0051
            ),
            f'trace sync {i}',
        )
    grip = hand[: place + 1] - blue[: place + 1]
    drift = np.linalg.norm(grip - grip[0], axis=1).max()
    require(
        off[: place + 1, 2].min() > 100 and drift < 5 and series('width')[: place + 1].min() > 5, f'carry {i}'
    )
    return dict(
        start=i,
        shift_mm=shift,
        steps=r['steps'],
        extra_steps=r['steps'] - v['steps'],
        peak_step=start + peak + 1,
        peak_mm=proj[peak],
        lateral_peak_step_mm=lat[peak],
        peak_dx_mm=off[peak, 0],
        peak_dy_mm=off[peak, 1],
        recovered_step=start + back + 1,
        before_place_mm=xy[place],
        before_place_along_mm=proj[place],
        before_place_lat_mm=lat[place],
        before_release_mm=xy[release],
        max_after_return_mm=xy[back:].max(),
        carry_min_dz_mm=off[: place + 1, 2].min(),
        grip_drift_mm=drift,
        pink_motion_mm=np.linalg.norm(pink[:, :2] - pink[0, :2], axis=1).max(),
        release_step=r['release_step'],
        lift_step=r['lift_step'],
        final_mm=[x * 1000 for x in r['end']['offset']],
    )


def prefixes(root):
    table = pq.read_table(root / 'data', columns=['episode_index', 'index', 'action', 'observation.state'])
    table = table.sort_by([('index', 'ascending')])
    return np.split(
        np.hstack([np.asarray(table[k].to_pylist()) for k in ('action', 'observation.state')]),
        np.flatnonzero(np.diff(table['episode_index'].to_numpy())) + 1,
    )


def verify(trial, stage):
    dest = trial.resolve() / stage
    root = dest / 'datasets/local' / ('p5c_trial_' + stage)
    with (dest / 'diag.jsonl').open() as f:
        header = json.loads(next(f))
        rows = list(map(json.loads, f))
    require(
        header['mode'] == 'trial'
        and header['seed'] == 505
        and header['sm'] == 'p5c'
        and tuple(header['picks']) == GROUPS[stage] == tuple(r['attempt'] for r in rows),
        'pilot selection',
    )
    require([r['saved_total'] for r in rows] == list(range(1, len(rows) + 1)), 'exports')
    info = json.loads((root / 'meta/info.json').read_text())
    require(
        sorted(k for k in info['features'] if k.startswith('observation.images.')) == list(CAMS), 'camera keys'
    )
    base, vd = baseline()
    data = inspect_data(root, rows, videos=True)
    vb, trial_data = prefixes(DS / V5), prefixes(root)
    results = []
    for j, r in enumerate(rows):
        i = r['attempt'] - 1
        match_pair(r, base[i], data['episodes'][j], vd['episodes'][i])
        n = sum(r['phase_steps'][:4]) - 5
        require(np.array_equal(vb[i][:n], trial_data[j][:n]), f'prefix action/state {i + 1}')
        result = check_motion(r, base[i])
        print(
            'PASS',
            result['start'],
            result['shift_mm'],
            'peak/place/release mm',
            *(round(result[k], 3) for k in ('peak_mm', 'before_place_mm', 'before_release_mm')),
        )
        results.append(result)
    out = dict(status='PASS', stage=stage, sensors=header['sensors'], measurements=results, **data)
    (dest / 'PASS.json').write_text(json.dumps(out, allow_nan=False, indent=2) + '\n')
    print(
        'C1 PASS', stage, len(rows), data['frames'], 'frames per camera', len(data['video_samples']), 'sampled'
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('trial', type=Path)
    ap.add_argument('stage', choices=GROUPS)
    args = ap.parse_args()
    verify(args.trial, args.stage)
