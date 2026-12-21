"""P1 (handoff §3.1.1) summary: V5 checkpoints, h100, seed 42, 5 rounds each. Reads only existing files.

usage (workspace root): python3 -I offline-checks/p1_ckpt_summary.py b1 [ckpt ...]
Each run dir physical-ai26-course-project/outputs/v5_ckpt_dev/<batch>/<ckpt>/ holds the official <ts>.jsonl
(copied from outputs/rollout/) and diag.jsonl (rollout-diag.py). Reference for the reproduction check:
outputs/rollout/20261216-162030.jsonl + diagnostics/cup_v5_eval-rollout-diag-h100.jsonl (old 056170 h100 run).

Per episode, from the diag trace (hand, blue, pink): lift = diag lift_step; aligned = after lift both |dx| and
|dy| (blue - pink root) <= 20 mm at some step; at height = aligned and 80 <= dz <= 100 mm at the same step;
min dz while aligned; max +X = max(blue_x - pink_x) after lift. Official success = official JSONL status.
Failure label (first matching): success / no close / mid-air close (hand > 90 mm above blue root at close) /
missed grasp (closed, never lifted) / dropped (lost_step) / never aligned / aligned but too high / other.
"""
import glob
import json
import math
import os
import sys

WS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
REPO = os.path.join(WS, 'physical-ai26-course-project')
ORDER = ['056170', '011234', '022468', '033702', '044936']
STEPS = {'011234': 11234, '022468': 22468, '033702': 33702, '044936': 44936, '056170': 56170}
LOSS = {'011234': 0.157, '022468': 0.080, '033702': 0.057, '044936': 0.047, '056170': 0.043}


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def official(path):
    rows = jl(path)
    head = rows[0]
    eps = [r for r in rows if r.get('type') == 'episode']
    return head, eps


def flat(t):
    out = []
    for v in t:
        out.extend(v if isinstance(v, list) else [v])
    return out


def episode_metrics(a):
    T = [flat(t) for t in a['trace_full']]
    lift = a.get('lift_step')
    close = next((e for e in a['events'] if e.get('event') == 'close'), None)
    m = dict(trace_steps=len(T), steps=a['steps'], lift=lift, lost=a.get('lost_step'), aligned=False, at_height=False,
             min_dz_aligned=None, max_dx=None, close_xy=None, close_dz=None)
    if close:
        m['close_xy'] = 1000 * math.dist(close['hand'][:2], close['blue'][:2])
        m['close_dz'] = 1000 * (close['hand'][2] - close['blue'][2])
    if lift:
        b0 = T[0][6]
        post = [r for r in T if r[6] - b0 > 0.03]
        if post:
            dxs = [1000 * (r[4] - r[7]) for r in post]
            m['max_dx'] = max(dxs)
            al = [r for r in post if abs(r[4] - r[7]) <= .02 and abs(r[5] - r[8]) <= .02]
            if al:
                m['aligned'] = True
                dz = [1000 * (r[6] - r[9]) for r in al]
                m['min_dz_aligned'] = min(dz)
                m['at_height'] = any(80 <= z <= 100 for z in dz)
    return m


def label(m, success):
    if success:
        return 'success'
    if m['close_dz'] is None:
        return 'no close'
    if not m['lift']:
        return 'mid-air close' if m['close_dz'] > 90 else 'missed grasp'
    if m['lost']:
        return 'dropped'
    if not m['aligned']:
        return 'never aligned'
    if m['min_dz_aligned'] is not None and m['min_dz_aligned'] > 100:
        return 'aligned but too high'
    return 'other'


def load_run(run):
    offs = [p for p in glob.glob(os.path.join(run, '2026*.jsonl'))]
    assert len(offs) == 1, (run, offs)
    head, eps = official(offs[0])
    diag = [r for r in jl(os.path.join(run, 'diag.jsonl')) if r.get('type') == 'attempt']
    return os.path.basename(offs[0]), head, eps, diag


def main():
    if sys.argv[1:2] != ['b1']:
        raise SystemExit('E50 reproduction only. Use p15_descent.py b2 for the paired replication.')
    batch = sys.argv[1]
    cks = sys.argv[2:] or ORDER
    ref_head, ref_eps = official(os.path.join(REPO, 'outputs/rollout/20261216-162030.jsonl'))
    ref_diag = [r for r in jl(os.path.join(WS, 'diagnostics/cup_v5_eval-rollout-diag-h100.jsonl'))
                if r.get('type') == 'attempt']
    table, out = {}, {}
    for ck in cks:
        run = os.path.join(REPO, 'outputs/v5_ckpt_dev', batch, ck)
        if not os.path.isdir(run):
            continue
        ts, head, eps, diag = load_run(run)
        assert len(eps) == 5 and len(diag) == 5, (ck, len(eps), len(diag))
        same_start = [e['factors'] == r['factors'] and e['instruction'] == r['instruction']
                      for e, r in zip(eps, ref_eps)]
        print(f'== {ck} ({STEPS[ck]:,} updates, last logged loss {LOSS[ck]})  official {ts}')
        print(f'   eval_sha256 same as reference: {head["eval_sha256"] == ref_head["eval_sha256"]}; seed {head["seed"]}; '
              f'episode_length_s {head["episode_length_s"]}; factors+instruction identical per episode: {same_start}')
        rows = []
        for e, a in zip(eps, diag):
            m = episode_metrics(a)
            succ = e['status'] == 'succeeded'
            m.update(ep=e['episode'], success=succ, label=label(m, succ))
            rows.append(m)
            f = lambda v, k=0: '—' if v is None else f'{v:.{k}f}'
            print(f"   ep{m['ep']} {m['label']:22s} steps {m['steps']:4d} close xy {f(m['close_xy'], 1)} dz {f(m['close_dz'])} "
                  f"lift {m['lift'] or '—'} aligned {m['aligned']!s:5} minDz {f(m['min_dz_aligned'])} maxDx {f(m['max_dx'])}")
        n = len(rows)
        lifted = sum(bool(r['lift']) for r in rows)
        al = sum(r['aligned'] for r in rows)
        ah = sum(r['at_height'] for r in rows)
        s = sum(r['success'] for r in rows)
        print(f'   success {s}/{n} · lift {lifted}/{n} · aligned/lifted {al}/{lifted} · at-height/aligned {ah}/{al}')
        table[ck] = [r['success'] for r in rows]
        out[ck] = dict(official=ts, rows=rows, success=s, lift=lifted, aligned=al, at_height=ah, same_start=same_start,
                       eval_sha_same=head['eval_sha256'] == ref_head['eval_sha256'])
    if '056170' in out:
        print('== reproduction of 056170 vs old run 20261216-162030')
        old = [r['status'] == 'succeeded' for r in ref_eps]
        old_lift = [bool(a.get('lift_step')) for a in ref_diag]
        new = out['056170']
        print(f'   old success {old} lift {sum(old_lift)}/5; new success {table["056170"]} lift {new["lift"]}/5')
        for i, (e, a) in enumerate(zip(ref_eps, ref_diag)):
            m = episode_metrics(a)
            n_ = new['rows'][i]
            g = lambda v: '—' if v is None else f'{v:.0f}'
            print(f"   ep{i} old {label(m, e['status'] == 'succeeded'):22s} close xy {g(m['close_xy'])} dz {g(m['close_dz'])} lift {m['lift'] or '—'}"
                  f" | new {n_['label']:22s} close xy {g(n_['close_xy'])} dz {g(n_['close_dz'])} lift {n_['lift'] or '—'}")
    if len(table) > 1 and '056170' in table:
        print('== episode x checkpoint (S = success)')
        print('   ep  ' + '  '.join(f'{c}' for c in table))
        for i in range(5):
            print(f'   {i}   ' + '  '.join(('  S   ' if table[c][i] else '  .   ') for c in table))
        base = table['056170']
        for c in table:
            if c == '056170':
                continue
            both = sum(a and b for a, b in zip(table[c], base))
            only_mid = sum(a and not b for a, b in zip(table[c], base))
            only_last = sum(b and not a for a, b in zip(table[c], base))
            none = sum(not a and not b for a, b in zip(table[c], base))
            print(f'   {c} vs 056170: both {both}, only {c} {only_mid}, only 056170 {only_last}, neither {none}')
    dst = os.path.join(REPO, 'outputs/v5_ckpt_dev', batch, 'summary.json')
    json.dump(out, open(dst, 'w'), indent=1)
    print('wrote', dst)


if __name__ == '__main__':
    main()
