"""P2 step 2 (handoff §3.2): check the temporary V7.8-C2 trial recordings made with --export-mode act.

usage (workspace root): physical-ai26-course-project/.venv/bin/python -I offline-checks/p2_trial_check.py <scratch_lerobot_root>
Reads diagnostics/p2_act_seed505.jsonl, diagnostics/p2_act_seed606.jsonl, the logs p2_act_seed*.log, the reference
diagnostics/v78_seed505.jsonl and the temporary LeRobot datasets <root>/local/p2_act_seed*/. Writes
experiment_records/p2_trial_summary.json and experiment_records/p2_trial_attempts.csv.

Checks
  setup      header: auto, sm v7, save rule eval, export mode act, rule version, V7.8-C2 config equal to v78_seed505
             (carry_first_brake=None, a field added with V7.9, means no override and is treated as absent)
  505 vs v78 per attempt: start cups, light, gripper yaw, steps, phase steps, settle firsts, reject reasons and the
             full post-step log (hand after each command) must be identical -> the export mode did not change control
  decisions  strict decision recomputed offline = recorder's strict; act decision recomputed = applied; EXPORT log
             lines agree; saved_this = act decision
  export     dataset episodes = act-saved attempts, in order; frames per episode = attempt steps - 5 (the recorder
             drops the first 5 frames: 50/50 V5 Eval episodes); meta readable
  continuity post-step log steps contiguous over the whole attempt (phase 5 end, phase 6, phase 7 open/close)
Measures per attempt (rows: total, phase, ref xyz, hand xyz, blue xyz, pink xyz; phases 0-based in the logs)
  hand peak past goal for phases 1 and 5 (monitor), positive crossings of the goal plane (phase rows + first row of
  the next phase), carry end speed along d, first-step drift of the place descent along d, lateral drift during the
  place descent, cups' XY distance at place start, phase 2 empty descent: largest hand-blue XY offset and the offset
  at the close command, open command step, blue-pink dz at open, steps left to 1,200, final cups XY, wall time.
"""
import csv
import glob
import json
import math
import os
import re
import statistics as st
import sys

WS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, WS)
import cup_export_rule as rule  # noqa: E402

RUNS = [('p2_act_seed505', 505, 3), ('p2_act_seed606', 606, 10)]
REF = 'v78_seed505'
SKIPPED_FRAMES = 5
SKIP_HEADER = {'time', 'dataset', 'seed', 'count', 'export_mode', 'export_rule'}


def jl(path):
    with open(path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return rows[0], [r for r in rows if r.get('type') == 'attempt']


def proj(p, q, d):
    return (p[0] - q[0]) * d[0] + (p[1] - q[1]) * d[1]


def phase_rows(log, ph):
    return [r for r in log if r[1] == ph]


def crossings(log, ph, d):
    rows = phase_rows(log, ph)
    if not rows or d is None:
        return None, []
    goal = rows[-1][2:5]                                    # the reference ends on the goal
    nxt = [r for r in log if r[0] > rows[-1][0]][:1]
    e = [proj(r[5:8], goal, d) for r in rows + nxt]
    steps = [i + 1 for i in range(1, len(e)) if e[i] > 0 >= e[i - 1]]
    return round(max(e) * 1000, 4), steps


def measures(rec):
    log = rec['sm_post_log']
    mv = rec['moves']
    d1 = mv['above_blue']['overshoot']['dir']
    d5 = mv['carry']['overshoot']['dir']
    out = {}
    out['p1_peak_mm'], out['p1_cross'] = crossings(log, 0, d1)
    out['p5_peak_mm'], out['p5_cross'] = crossings(log, 4, d5)
    out['p1_monitor_mm'] = mv['above_blue']['overshoot']['max_hand_mm']
    out['p5_monitor_mm'] = mv['carry']['overshoot']['max_hand_mm']
    seg = rec['segments']
    out['carry_end_v_along'] = (seg.get('4') or {}).get('end_v_along')
    carry, place = phase_rows(log, 4), phase_rows(log, 5)
    out['place_first_step_drift_mm'] = (round(proj(place[0][5:8], carry[-1][5:8], d5) * 1000, 4)
                                        if carry and place else None)
    out['place_lat_drift_max_mm'] = (seg.get('5') or {}).get('drift_lat_max_mm')
    out['place_start_xy_mm'] = (seg.get('5') or {}).get('cups_xy_at_place_start_mm')
    desc = phase_rows(log, 1)
    out['p2_hand_blue_xy_max_mm'] = (round(max(math.hypot(r[5] - r[8], r[6] - r[9]) for r in desc) * 1000, 3)
                                     if desc else None)
    ev = {e['event']: e for e in rec.get('events', [])}
    close = ev.get('close')
    out['close_hand_blue_xy_mm'] = (round(math.hypot(close['hand'][0] - close['blue'][0],
                                                     close['hand'][1] - close['blue'][1]) * 1000, 3) if close else None)
    out['lift_width_m'] = (ev.get('lifted') or {}).get('width')
    op = ev.get('open')
    out['open_step'] = op['step'] if op else None
    out['open_dz_mm'] = round(op['offset'][2] * 1000, 1) if op else None
    out['open_steps_left'] = 1200 - op['step'] if op else None
    end = rec.get('end') or {}
    off = end.get('offset')
    out['final_xy_mm'] = [round(off[0] * 1000, 1), round(off[1] * 1000, 1)] if off else None
    totals = [r[0] for r in log]
    out['log_contiguous'] = totals == list(range(totals[0], totals[0] + len(totals))) if totals else False
    out['phases_logged'] = sorted({r[1] for r in log})
    return out


def dataset_episodes(root, name):
    import pyarrow.parquet as pq
    base = os.path.join(root, 'local', name)
    if not os.path.isdir(base):
        return None
    info = json.load(open(os.path.join(base, 'meta', 'info.json')))
    lengths = []
    for f in sorted(glob.glob(os.path.join(base, 'meta', 'episodes', '**', '*.parquet'), recursive=True)):
        t = pq.read_table(f, columns=['episode_index', 'length']).to_pydict()
        lengths += list(zip(t['episode_index'], t['length']))
    frames = 0
    for f in sorted(glob.glob(os.path.join(base, 'data', '**', '*.parquet'), recursive=True)):
        frames += pq.read_metadata(f).num_rows
    return dict(total_episodes=info.get('total_episodes'), total_frames=info.get('total_frames'), fps=info.get('fps'),
                codebase_version=info.get('codebase_version'), episodes=sorted(lengths), data_rows=frames,
                features=sorted(info.get('features', {})))


def log_lines(name):
    path = os.path.join(WS, f'{name}.log')
    res, exp = {}, {}
    for line in open(path, errors='replace'):
        m = re.match(r'RESULT (\d+) (\w+) .* wall ([\d.]+)s', line)
        if m:
            res[int(m.group(1))] = dict(success=m.group(2) == 'True', wall_s=float(m.group(3)))
        m = re.match(r'EXPORT (\d+) mode (\w+) strict (\w+) act (\w+) applied (\w+)', line)
        if m:
            exp[int(m.group(1))] = dict(mode=m.group(2), strict=m.group(3) == 'True', act=m.group(4) == 'True',
                                        applied=m.group(5) == 'True')
    return res, exp


def q(values):
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    p90 = v[min(len(v) - 1, math.ceil(0.9 * len(v)) - 1)]
    return dict(n=len(v), median=round(st.median(v), 4), p90=round(p90, 4), max=round(v[-1], 4))


def main():
    root = sys.argv[1]
    problems = []
    ref_head, ref_att = jl(os.path.join(WS, 'diagnostics', f'{REF}.jsonl'))
    rows, summary = [], dict(rule=rule.VERSION, runs={})
    for name, seed, n in RUNS:
        head, att = jl(os.path.join(WS, 'diagnostics', f'{name}.jsonl'))
        if (head.get('mode'), head.get('sm'), head.get('save_rule'), head.get('export_mode'), head.get('export_rule'),
                head.get('seed'), head.get('count')) != ('auto', 'v7', 'eval', 'act', rule.VERSION, seed, n):
            problems.append(f'{name}: header setup mismatch')
        v7 = dict(head.get('v7') or {})
        if v7.get('carry_first_brake', 'absent') is None:   # field added with V7.9; None = no first-brake override
            del v7['carry_first_brake']
        diff = {k for k in set(head) | set(ref_head) if k not in SKIP_HEADER
                and (v7 if k == 'v7' else head.get(k)) != ref_head.get(k)}
        if diff:
            problems.append(f'{name}: header differs from {REF} in {sorted(diff)}')
        if [r['attempt'] for r in att] != list(range(1, n + 1)):
            problems.append(f'{name}: attempts {[r["attempt"] for r in att]}')
        res, exp = log_lines(name)
        saved_order = []
        for rec in att:
            i = rec['attempt']
            ok = bool(rec.get('sm_success')) and bool(rec.get('eval_success'))
            d = rule.decide(rec, rec.get('eval_rule_ok'))
            ex = rec.get('export') or {}
            if rec.get('eval_rule_ok') != ok:
                problems.append(f'{name}/{i}: eval_rule_ok {rec.get("eval_rule_ok")} vs diag {ok}')
            if (d['strict_save'], d['act_save']) != (ex.get('strict_save'), ex.get('act_save')):
                problems.append(f'{name}/{i}: offline decision {d["strict_save"], d["act_save"]} != recorded')
            if ex.get('applied_save') != ex.get('act_save') or rec.get('saved_this') != ex.get('act_save'):
                problems.append(f'{name}/{i}: applied/saved_this != act decision')
            e = exp.get(i)
            if not e or (e['strict'], e['act'], e['applied']) != (ex.get('strict_save'), ex.get('act_save'), ex.get('applied_save')):
                problems.append(f'{name}/{i}: EXPORT log line mismatch {e}')
            if rec.get('saved_this'):
                saved_order.append((i, rec['steps']))
            m = measures(rec)
            if not m['log_contiguous'] or m['phases_logged'] != list(range(8)):
                problems.append(f'{name}/{i}: post-step log gap or missing phase {m["phases_logged"]}')
            row = dict(run=name, attempt=i, label=rec['label'], flags=rec.get('flags'), steps=rec['steps'],
                       eval_ok=ok, strict=ex.get('strict_save'), act=ex.get('act_save'), saved=rec.get('saved_this'),
                       reasons=rec.get('reject_reasons'), act_reasons=ex.get('act_reasons'),
                       waived=[(w['phase'], w['max_hand_mm']) for w in ex.get('waived', [])],
                       phase_steps=rec.get('phase_steps'), settle=(rec['moves'].get('carry') or {}).get('settle'),
                       light=rec.get('light'), start=[rec['phases'][0]['blue'], rec['phases'][0]['pink']],
                       wall_s=(res.get(i) or {}).get('wall_s'), **m)
            if name.endswith('505'):
                r0 = ref_att[i - 1]
                same = {k: rec.get(k) == r0.get(k) for k in ('steps', 'phase_steps', 'reject_reasons', 'light', 'end_reasons')}
                same['start'] = rec['phases'][0] == r0['phases'][0]
                same['settle'] = rec['moves']['carry']['settle'] == r0['moves']['carry']['settle']
                a, b = rec['sm_post_log'], r0['sm_post_log']
                first = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)
                same['post_log'] = len(a) == len(b) and first is None
                row['vs_v78'] = dict(same, first_post_log_diff=first, rows=(len(a), len(b)))
                if not all(same.values()):
                    problems.append(f'{name}/{i}: differs from {REF} {[k for k, v in same.items() if not v]}')
            rows.append(row)
        ds = dataset_episodes(root, name)
        if ds is None:
            if saved_order:
                problems.append(f'{name}: dataset missing but {len(saved_order)} attempts saved')
        else:
            if ds['total_episodes'] != len(saved_order) or len(ds['episodes']) != len(saved_order):
                problems.append(f'{name}: dataset episodes {ds["total_episodes"]} != saved {len(saved_order)}')
            elif [ln for _, ln in ds['episodes']] != [s - SKIPPED_FRAMES for _, s in saved_order]:
                problems.append(f'{name}: episode lengths {[ln for _, ln in ds["episodes"]]} != steps-5 {[s - SKIPPED_FRAMES for _, s in saved_order]}')
            if ds['total_frames'] != ds['data_rows']:
                problems.append(f'{name}: info total_frames {ds["total_frames"]} != data rows {ds["data_rows"]}')
        summary['runs'][name] = dict(attempts=len(att), saved=len(saved_order), saved_attempts=[i for i, _ in saved_order],
                                     strict_would_save=sum(r['strict'] for r in rows if r['run'] == name),
                                     dataset=ds, wall_s=round(sum(r['wall_s'] or 0 for r in rows if r['run'] == name), 1))
    keys = ['p1_monitor_mm', 'p5_monitor_mm', 'carry_end_v_along', 'place_first_step_drift_mm',
            'place_lat_drift_max_mm', 'place_start_xy_mm', 'p2_hand_blue_xy_max_mm', 'close_hand_blue_xy_mm',
            'open_dz_mm', 'open_steps_left', 'steps', 'wall_s']
    summary['stats'] = {k: q([r[k] for r in rows]) for k in keys}
    summary['stats']['abs_place_first_step_drift_mm'] = q([abs(r['place_first_step_drift_mm']) for r in rows
                                                           if r['place_first_step_drift_mm'] is not None])
    summary['p5_crossings'] = {f'{r["run"]}/{r["attempt"]}': r['p5_cross'] for r in rows}
    summary['problems'] = problems
    summary['attempts'] = rows
    out = os.path.join(WS, 'experiment_records')
    with open(os.path.join(out, 'p2_trial_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    cols = ['run', 'attempt', 'label', 'steps', 'eval_ok', 'strict', 'act', 'saved', 'waived', 'act_reasons', 'reasons',
            'p1_monitor_mm', 'p5_monitor_mm', 'p5_cross', 'carry_end_v_along', 'place_first_step_drift_mm',
            'place_lat_drift_max_mm', 'place_start_xy_mm', 'p2_hand_blue_xy_max_mm', 'close_hand_blue_xy_mm',
            'open_step', 'open_dz_mm', 'open_steps_left', 'final_xy_mm', 'wall_s', 'flags']
    with open(os.path.join(out, 'p2_trial_attempts.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})
    for r in rows:
        print(f'{r["run"][-7:]} {r["attempt"]:>2} {r["label"]:<22} steps {r["steps"]:>4} strict {r["strict"]!s:<5} '
              f'act {r["act"]!s:<5} waived {r["waived"]} p5x {r["p5_cross"]} place {r["place_start_xy_mm"]} '
              f'open dz {r["open_dz_mm"]} left {r["open_steps_left"]} act_reasons {r["act_reasons"]}')
    for k, v in summary['stats'].items():
        print(f'  {k}: {v}')
    for name, s in summary['runs'].items():
        print(name, {k: v for k, v in s.items() if k != 'dataset'}, 'dataset',
              None if not s['dataset'] else {k: s['dataset'][k] for k in ('total_episodes', 'total_frames', 'fps', 'codebase_version', 'episodes')})
    print('PROBLEMS' if problems else 'all checks passed', problems)


if __name__ == '__main__':
    main()
