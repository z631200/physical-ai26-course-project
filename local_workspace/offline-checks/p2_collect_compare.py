"""P2-4 (handoff §3.2): compare the V5 Eval demonstrations with the formal V7.8-C2 ACT demonstrations.

usage (workspace root): physical-ai26-course-project/.venv/bin/python -I offline-checks/p2_collect_compare.py
Inputs
  diagnostics/cup_v5_eval.jsonl                 V5 Eval, seed 505, 50 attempts, 50 saved (dataset cup_v5_eval)
  diagnostics/cup_v78_c2_act_b{505,707,808}.jsonl  V7.8-C2 batches (all attempts)
  experiment_records/p2_collect_selection.json  the 50 selected V7.8-C2 demonstrations (p2_collect_select.py)
  datasets/local/cup_v5_eval, cup_v78_c2_act_b*  first-frame lighting per saved episode
Outputs
  experiment_records/p2_v5_v78_compare.json, p2_v5_v78_episodes.csv, figures/p2_v5_v78_demos.png

Rates are per attempt: controller success = official stacking condition at the end of the attempt (diag label
'success'); saved = exported by the recorder's rule (V5: eval rule; V7.8-C2: --export-mode act). Neither is an ACT
policy success rate. Episode measures use the 50 saved V5 demos and the 50 selected V7.8-C2 demos and are computed
the same way for both from the pre-command log sm_log (rows: total, phase, ref xyz, hand xyz, blue xyz, pink xyz;
phases 0-based: 0 above blue, 1 descend, 2 grasp, 3 lift, 4 carry, 5 place, 6 release, 7 retreat):
  overshoot of phase 1 / 5: d = horizontal unit vector from the phase's first reference to its last (the goal),
      e = (hand - goal) . d over the phase rows and the next phase's first row; peak = max e (mm, positive = past),
      crossings = number of e <= 0 -> e > 0 transitions
  carry end speed: (hand[last carry row] - hand[previous row]) . d, mm/step
  place first-step drift: (hand[first place row] - hand[last carry row]) . d, mm
  place lateral drift: max |(hand - hand[first place row]) . n| over the place rows, n = d rotated +90 deg, mm
  cups' XY distance at place start: |blue - pink| (XY) on the first place row, mm
  open: diag 'open' event: blue-pink dz (mm) and steps left to the 1,200-step limit
  frames = recorded steps - 5 (recorder drops 5 frames); phase durations from phase_steps
  phase 2 empty descent (phase index 1): largest hand-blue XY offset over its rows; offset at the 'close' event
  still frames (from the LeRobot datasets cup_v5_eval / cup_v78_c2_act, episode order = saved / selected order):
      frame t >= 1 is still when max over the 7 arm joints |x_t - x_(t-1)| < 1e-4 rad (about 0.006 rad/s at 60 Hz),
      counted separately for action (joint targets) and observation.state (joint positions), plus the longest run;
      state-still frames are also attributed to the controller phase of step = frame + 5 (sm_log has one row per step)
V7.8-C2 also has its own monitor values (moves.*.overshoot, post-command log); they are listed separately.
"""
import csv
import glob
import json
import math
import os
import statistics as st
import sys

import pyarrow.parquet as pq

WS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
DS = os.path.join(WS, 'physical-ai26-course-project', 'datasets', 'local')
PHASES = ['above_blue', 'descend', 'grasp', 'lift', 'carry', 'place', 'release', 'retreat']
SKIP = 5


def jl(path):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[0], [r for r in rows if r.get('type') == 'attempt']


def rows_of(log, ph):
    return [r for r in log if r[1] == ph]


def overshoot(log, ph):
    rows = rows_of(log, ph)
    if len(rows) < 2:
        return None, None
    a, g = rows[0][2:4], rows[-1][2:4]
    n = math.hypot(g[0] - a[0], g[1] - a[1])
    if n < 1e-4:
        return None, None
    d = ((g[0] - a[0]) / n, (g[1] - a[1]) / n)
    nxt = [r for r in log if r[0] > rows[-1][0]][:1]
    e = [(r[5] - g[0]) * d[0] + (r[6] - g[1]) * d[1] for r in rows + nxt]
    cross = sum(1 for i in range(1, len(e)) if e[i] > 0 >= e[i - 1])
    return round(max(e) * 1000, 4), cross


def measures(rec):
    log = rec['sm_log']
    m = {}
    m['p1_peak_mm'], m['p1_cross'] = overshoot(log, 0)
    m['p5_peak_mm'], m['p5_cross'] = overshoot(log, 4)
    carry, place = rows_of(log, 4), rows_of(log, 5)
    a, g = carry[0][2:4], carry[-1][2:4]
    n = math.hypot(g[0] - a[0], g[1] - a[1])
    d = ((g[0] - a[0]) / n, (g[1] - a[1]) / n)
    nv = (-d[1], d[0])
    dot = lambda p, q, u: (p[0] - q[0]) * u[0] + (p[1] - q[1]) * u[1]
    m['carry_end_v_mm'] = round(dot(carry[-1][5:7], carry[-2][5:7], d) * 1000, 4)
    m['place_first_drift_mm'] = round(dot(place[0][5:7], carry[-1][5:7], d) * 1000, 4)
    m['place_lat_drift_mm'] = round(max(abs(dot(r[5:7], place[0][5:7], nv)) for r in place) * 1000, 4)
    p0 = place[0]
    m['place_start_xy_mm'] = round(math.hypot(p0[8] - p0[11], p0[9] - p0[12]) * 1000, 3)
    ev = {e['event']: e for e in rec['events']}
    op = ev.get('open')
    m['open_dz_mm'] = round(op['offset'][2] * 1000, 1) if op else None
    m['open_steps_left'] = 1200 - op['step'] if op else None
    m['frames'] = rec['steps'] - SKIP
    for i, name in enumerate(PHASES):
        m[f'steps_{name}'] = rec['phase_steps'][i] if len(rec.get('phase_steps', [])) > i else None
    m['final_xy_mm'] = round(math.hypot(rec['end']['offset'][0], rec['end']['offset'][1]) * 1000, 2)
    desc = rows_of(log, 1)
    m['p2_hand_blue_xy_max_mm'] = round(max(math.hypot(r[5] - r[8], r[6] - r[9]) for r in desc) * 1000, 3) if desc else None
    cl = ev.get('close')
    m['close_hand_blue_xy_mm'] = (round(math.hypot(cl['hand'][0] - cl['blue'][0], cl['hand'][1] - cl['blue'][1]) * 1000, 3)
                                  if cl else None)
    return m


STILL_RAD = 1e-4


def still_frames(name, logs=None):
    """Per episode (in order): frames, still frames by action / state (7 arm joints) and the longest still run.
    With logs (sm_log per episode, same order) state-still frames are also counted per phase (step = frame + 5)."""
    import numpy as np
    fs = sorted(glob.glob(os.path.join(DS, name, 'data', '**', '*.parquet'), recursive=True))
    ep, a, s = [], [], []
    for f in fs:
        t = pq.read_table(f, columns=['episode_index', 'action', 'observation.state']).to_pydict()
        ep += t['episode_index']; a += t['action']; s += t['observation.state']
    ep, a, s = np.array(ep), np.array(a)[:, :7], np.array(s)[:, :7]
    out = []
    for e in sorted(set(ep.tolist())):
        m = ep == e
        row = dict(dataset_frames=int(m.sum()))
        for key, x in (('action', a[m]), ('state', s[m])):
            still = np.abs(np.diff(x, axis=0)).max(1) < STILL_RAD
            run = best = 0
            for v in still:
                run = run + 1 if v else 0
                best = max(best, run)
            row[f'still_{key}'] = int(still.sum())
            row[f'still_{key}_longest'] = best
            if key == 'state' and logs is not None:
                log = logs[len(out)]
                if len(log) != row['dataset_frames'] + SKIP:
                    sys.exit(f'{name} episode {e}: sm_log {len(log)} rows != frames + {SKIP}')
                ph = {}
                for f in np.nonzero(still)[0] + 1:
                    k = PHASES[log[f + SKIP][1]]
                    ph[k] = ph.get(k, 0) + 1
                row['still_state_by_phase'] = ph
        out.append(row)
    return out


def first_lights(name):
    """First-frame lighting.rect_light of every episode of a dataset, in episode order."""
    base = os.path.join(DS, name)
    out = {}
    for f in sorted(glob.glob(os.path.join(base, 'data', '**', '*.parquet'), recursive=True)):
        t = pq.read_table(f, columns=['episode_index', 'frame_index', 'lighting.rect_light']).to_pydict()
        for e, fi, li in zip(t['episode_index'], t['frame_index'], t['lighting.rect_light']):
            if fi == 0:
                out[e] = [round(float(x), 3) for x in li]
    return [out[k] for k in sorted(out)]


def q(v):
    v = sorted(x for x in v if x is not None)
    if not v:
        return None
    return dict(n=len(v), median=round(st.median(v), 4), p90=round(v[min(len(v) - 1, math.ceil(0.9 * len(v)) - 1)], 4),
                max=round(v[-1], 4), min=round(v[0], 4))


def start(rec):
    p = rec['phases'][0]
    return [round(p['blue'][0], 4), round(p['blue'][1], 4), round(p['pink'][0], 4), round(p['pink'][1], 4)]


def reason_category(x):
    """Group the recorder's act_reasons strings (cup_export_rule.act_checks / V7 reasons) into categories."""
    if 'apart at place start' in x:
        return 'place_start_xy>3mm'
    if 'phase 5' in x or 'capped phases' in x:
        return 'phase5_cap_or_not_c2'
    if x.startswith('infeasible'):
        return 'along_infeasible'
    if 'nominal reference past goal' in x:
        return 'reference_overshoot (not waivable)'
    return 'other: ' + x.split(' (')[0]


def main():
    _, v5 = jl(os.path.join(WS, 'diagnostics', 'cup_v5_eval.jsonl'))
    sel = json.load(open(os.path.join(WS, 'experiment_records', 'p2_collect_selection.json')))
    v5_light = first_lights('cup_v5_eval')
    v5_saved = [r for r in v5 if r.get('saved_this')]
    batches = {}
    for b in sel['batches']:
        if b.get('ran'):
            head, att = jl(os.path.join(WS, 'diagnostics', f'cup_v78_c2_act_{b["batch"]}.jsonl'))
            lights = first_lights(f'cup_v78_c2_act_{b["batch"]}')
            saved = [r for r in att if r.get('saved_this')]
            if len(lights) != len(saved):
                raise SystemExit(f'{b["batch"]}: {len(lights)} dataset episodes vs {len(saved)} saved attempts')
            for r, li in zip(saved, lights):
                r['_ds_light'] = li
            batches[b['batch']] = att
    v7_all = [(bn, r) for bn, att in batches.items() for r in att]
    chosen = {(e['batch'], e['attempt']) for e in sel['episodes']}
    v7_sel = [r for bn, r in v7_all if (bn, r['attempt']) in chosen]

    # starts and lighting: main batch attempt k vs V5 attempt k (same seed 505)
    pair = []
    for r in batches.get('b505', []):
        k = r['attempt']
        v = v5[k - 1]
        li7 = r.get('_ds_light') or [round(float(x), 3) for x in (r.get('light') or [])]
        li5 = v5_light[k - 1] if v.get('saved_this') else None
        pair.append(dict(attempt=k, same_start=start(r) == start(v), max_start_diff_mm=round(
            max(abs(a - b) for a, b in zip(start(r), start(v))) * 1000, 2), light_v78=li7, light_v5=li5,
            same_light=None if li5 is None else all(abs(a - b) <= 1e-3 * max(1, abs(b)) for a, b in zip(li7, li5)),
            light_source='dataset' if r.get('_ds_light') else 'diag'))
    v5_starts = {tuple(start(r)) for r in v5_saved}
    v7_starts = {tuple(start(r)): bn for bn, r in v7_all if (bn, r['attempt']) in chosen}
    common = [s for s in v7_starts if s in v5_starts]
    starts = dict(common=len(common), v78_only=len(v7_starts) - len(common), v5_only=len(v5_starts - set(v7_starts)),
                  v78_from_supplements=sum(1 for bn in v7_starts.values() if bn != 'b505'),
                  v78_only_by_batch={bn: sum(1 for s, b in v7_starts.items() if b == bn and s not in v5_starts)
                                     for bn in batches})

    def rates(att, rule):
        n = len(att)
        succ = sum(r['label'] == 'success' for r in att)
        saved = sum(bool(r.get('saved_this')) for r in att)
        return dict(attempts=n, controller_success=succ, controller_success_rate=round(succ / n, 4),
                    saved=saved, saved_rate=round(saved / n, 4), rule=rule)
    rate = dict(v5=rates(v5, 'eval rule (V5 sm)'),
                v78={bn: rates(att, '--export-mode act') for bn, att in batches.items()},
                v78_total=rates([r for _, r in v7_all], '--export-mode act'))
    rate['v78_strict_would_save'] = sum(bool((r.get('export') or {}).get('strict_save')) for _, r in v7_all)
    reasons = {}
    for bn, r in v7_all:
        if not r.get('saved_this'):
            for x in (r.get('export') or {}).get('act_reasons', []) or [f'label {r["label"]}']:
                reasons[x.split(' (')[0]] = reasons.get(x.split(' (')[0], 0) + 1
    rejected = [dict(batch=bn, attempt=r['attempt'], label=r['label'], act_reasons=(r.get('export') or {}).get('act_reasons'),
                     strict_save=(r.get('export') or {}).get('strict_save'),
                     categories=sorted({reason_category(x) for x in (r.get('export') or {}).get('act_reasons') or []}))
                for bn, r in v7_all if not r.get('saved_this')]
    # attempts per category (an attempt counts once per category) and per exact category combination
    cat_attempts, cat_combos = {}, {}
    for x in rejected:
        for c in x['categories']:
            cat_attempts[c] = cat_attempts.get(c, 0) + 1
        k = ' + '.join(x['categories'])
        cat_combos[k] = cat_combos.get(k, 0) + 1
    reject_categories = dict(rejected_attempts=len(rejected), attempts_per_category=cat_attempts,
                             combinations=cat_combos,
                             strict_would_save_among_rejected=sum(bool(x['strict_save']) for x in rejected))

    for bn, r in v7_all:
        r['_batch'] = bn
    ep_rows = []
    for name, recs in (('V5', v5_saved), ('V7.8-C2', v7_sel)):
        for r in recs:
            row = dict(set=name, attempt=r['attempt'], batch=r.get('_batch'), **measures(r))
            if name == 'V7.8-C2':
                mv = r['moves']
                row['monitor_p1_hand_mm'] = mv['above_blue']['overshoot']['max_hand_mm']
                row['monitor_p5_hand_mm'] = mv['carry']['overshoot']['max_hand_mm']
                row['seg_place_start_xy_mm'] = r['segments']['5'].get('cups_xy_at_place_start_mm')
            ep_rows.append(row)
    for name, ds_name in (('V5', 'cup_v5_eval'), ('V7.8-C2', 'cup_v78_c2_act')):
        rows = [r for r in ep_rows if r['set'] == name]
        sf = still_frames(ds_name, [r['sm_log'] for r in (v5_saved if name == 'V5' else v7_sel)])
        if len(sf) != len(rows):
            sys.exit(f'{ds_name}: {len(sf)} episodes vs {len(rows)} demos')
        for r, x in zip(rows, sf):
            if x['dataset_frames'] != r['frames']:
                sys.exit(f'{ds_name}: frames {x["dataset_frames"]} != {r["frames"]} ({r["batch"]} attempt {r["attempt"]})')
            r.update({k: v for k, v in x.items() if k != 'still_state_by_phase'})
            r['_still_by_phase'] = x['still_state_by_phase']
    keys = ['frames', 'p1_peak_mm', 'p1_cross', 'p5_peak_mm', 'p5_cross', 'carry_end_v_mm', 'place_first_drift_mm',
            'place_lat_drift_mm', 'place_start_xy_mm', 'open_dz_mm', 'open_steps_left', 'final_xy_mm',
            'p2_hand_blue_xy_max_mm', 'close_hand_blue_xy_mm', 'still_action', 'still_action_longest',
            'still_state', 'still_state_longest'] + \
           [f'steps_{p}' for p in PHASES]
    stats = {k: {s: q([row[k] for row in ep_rows if row['set'] == s]) for s in ('V5', 'V7.8-C2')} for k in keys}
    for k in ('carry_end_v_mm', 'place_first_drift_mm'):
        stats[f'abs_{k}'] = {s: q([abs(row[k]) for row in ep_rows if row['set'] == s]) for s in ('V5', 'V7.8-C2')}
    for k in ('p1_peak_mm', 'p5_peak_mm'):
        stats[f'{k}_positive'] = {s: sum(1 for row in ep_rows if row['set'] == s and row[k] is not None and row[k] > 0)
                                  for s in ('V5', 'V7.8-C2')}
    stats['still_state_by_phase_total'] = {}
    for name in ('V5', 'V7.8-C2'):
        agg = {}
        for row in ep_rows:
            if row['set'] == name:
                for k, v in row['_still_by_phase'].items():
                    agg[k] = agg.get(k, 0) + v
        stats['still_state_by_phase_total'][name] = {k: agg[k] for k in PHASES if k in agg}
    for row in ep_rows:
        row['still_state_by_phase'] = json.dumps(row.pop('_still_by_phase'), sort_keys=True)
    stats['monitor_p5_hand_mm'] = q([row.get('monitor_p5_hand_mm') for row in ep_rows if row['set'] == 'V7.8-C2'])
    stats['monitor_p1_hand_mm'] = q([row.get('monitor_p1_hand_mm') for row in ep_rows if row['set'] == 'V7.8-C2'])

    out = dict(rates=rate, reject_reasons=reasons, reject_categories=reject_categories, rejected=rejected, starts=starts,
               v5_pairing_b505=dict(attempts=len(pair), same_start=sum(p['same_start'] for p in pair),
                                    light_checked=sum(p['same_light'] is not None for p in pair),
                                    same_light=sum(bool(p['same_light']) for p in pair), rows=pair),
               stats=stats, episodes=ep_rows)
    od = os.path.join(WS, 'experiment_records')
    with open(os.path.join(od, 'p2_v5_v78_compare.json'), 'w') as f:
        json.dump(out, f, indent=1)
    cols = list(dict.fromkeys(k for r in ep_rows for k in r))
    with open(os.path.join(od, 'p2_v5_v78_episodes.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(ep_rows)
    figure(ep_rows, os.path.join(od, 'figures', 'p2_v5_v78_demos.png'))
    print(json.dumps(dict(rates=rate, reject_categories=reject_categories, starts=starts,
                          pairing={k: v for k, v in out['v5_pairing_b505'].items() if k != 'rows'}), indent=1))
    for k, v in stats.items():
        print(f'{k}: V5 {v.get("V5") if isinstance(v, dict) and "V5" in v else ""} | V7.8 {v.get("V7.8-C2") if isinstance(v, dict) and "V7.8-C2" in v else v}')


def figure(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = [('frames', 'frames per episode'), ('p5_peak_mm', 'phase 5 peak along-track overshoot (mm)'),
              ('p1_peak_mm', 'phase 1 peak overshoot (mm)'), ('place_start_xy_mm', "cups' XY at place start (mm)"),
              ('place_lat_drift_mm', 'lateral hand drift in place descent (mm)'),
              ('open_steps_left', 'steps left at gripper open')]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    colors = {'V5': '#4C72B0', 'V7.8-C2': '#DD8452'}
    for ax, (k, title) in zip(axes.flat, panels):
        data = [[r[k] for r in rows if r['set'] == s and r[k] is not None] for s in ('V5', 'V7.8-C2')]
        bp = ax.boxplot(data, tick_labels=['V5 (50)', 'V7.8-C2 (50)'], widths=0.5, patch_artist=True, showfliers=False)
        for patch, s in zip(bp['boxes'], ('V5', 'V7.8-C2')):
            patch.set_facecolor(colors[s]); patch.set_alpha(0.35)
        for i, d in enumerate(data):
            ax.scatter([i + 1 + (j % 7 - 3) * 0.03 for j in range(len(d))], d, s=9, color=list(colors.values())[i], zorder=3)
        if 'overshoot' in title:
            ax.axhline(0, color='grey', lw=0.8, ls='--')
        ax.set_title(title, fontsize=10)
        ax.grid(axis='y', alpha=0.3)
    fig.suptitle('Saved demonstrations: V5 Eval vs V7.8-C2 ACT (pre-command log, same definitions)', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == '__main__':
    main()
