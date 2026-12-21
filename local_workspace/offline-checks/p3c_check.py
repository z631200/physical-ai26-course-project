"""P3-C (LOCAL_EVAL_HANDOFF.md §3, handoff §3.3.3): check and analyse the V7.8-C2 056170 development short test
(h100, seed 42, 5 rounds) and pair it with the V5 056170 run of P1 round 1 (b1, same seed, same evaluator).
Reads existing files only; no simulator.

usage (workspace root): physical-ai26-course-project/.venv/bin/python -I offline-checks/p3c_check.py
Inputs
  physical-ai26-course-project/outputs/v78_c2_dev/p3/056170/{official.jsonl, diag.jsonl, rollout.log, *sha256*.txt}
  physical-ai26-course-project/outputs/v5_ckpt_dev/b1/056170/{20261219-150547.jsonl, diag.jsonl}   (V5 reference)
Outputs  experiment_records/p3c/p3c_episodes.csv (10 rows: 5 V7.8-C2 + 5 V5), p3c_summary.json

Checks  official header (task, seed 42, 1 env, 20 s, evaluator sha, checkpoint path), diag argv (seed, rounds, h100,
        policy type, checkpoint), official episodes 0..4 and diag attempts 0..4 in order, outcome agreement
        (succeeded/succeeded, failed/timeout), complete trace_full, no '[diag] attach failed' in rollout.log,
        working copy unchanged except config.json (sha256_before/after), source = glows original (source_sha256)
Pairing episode i of both runs is matched only if blue/pink start, lighting and instruction are identical.
Events  P1.5 definitions, functions imported from p15_descent.py (lift, A, X, B, X3, B3, D at 3/5/7 mm, Z, R,
        D class, A->D, segment D->E, hold slip, chunk boundaries). Added here:
  steps_left_at_R = step limit (1,200 at 60 Hz for 20 s) - R
  stall after lift: hand still when its 3D displacement between consecutive recorded steps is < 0.1 mm
        (trace rounded to 0.1 mm); longest still run in [lift, min(R - 1, last)] and where it is (dz, cup XY);
        the same with 0.3 mm. Rollout hand motion only; not comparable to demonstration joint stillness.
Pairs   (blue cell, pink cell) of each start on the 3x3 spec grid (course lattice_index) and how many training
        episodes of cup_v78_c2_act and cup_v5_eval share that ordered pair (stores/<name>/dataset.ttl).
"""
import csv
import importlib.util
import json
import math
import os
import re
import sys

WS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
spec = importlib.util.spec_from_file_location('p15', os.path.join(WS, 'offline-checks', 'p15_descent.py'))
p15 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p15)

REPO = p15.REPO
RUNS = {
    'V7.8-C2': dict(dir=os.path.join(REPO, 'outputs/v78_c2_dev/p3/056170'), official='official.jsonl',
                    suffix='/v78_c2_dev/p3/056170/pretrained_model'),
    'V5': dict(dir=os.path.join(REPO, 'outputs/v5_ckpt_dev/b1/056170'), official='20261219-150547.jsonl',
               suffix='/v5_ckpt_dev/b1/056170/pretrained_model'),
}
SEED, N, LIMIT = 42, 5, 1200
OUT = os.path.join(WS, 'experiment_records', 'p3c')


def validate(name, cfg):
    off = p15.jl(os.path.join(cfg['dir'], cfg['official']))
    log = p15.jl(os.path.join(cfg['dir'], 'diag.jsonl'))
    head = off[0]
    exp = dict(type='header', task='Public-CupStacking-Eval-v0', seed=SEED, num_envs=1, episode_length_s=20,
               eval_sha256=p15.EVAL_SHA)
    bad = [k for k, v in exp.items() if head.get(k) != v]
    if bad or not head.get('checkpoint', '').endswith(cfg['suffix']):
        raise SystemExit(f'{name}: official header mismatch {bad} {head.get("checkpoint")}')
    args = log[0]['argv']
    for k, v in dict(seed=SEED, eval_rounds=N, num_envs=1, policy_action_horizon=100, policy_type='lerobot-act',
                     policy_checkpoint_path=head['checkpoint']).items():
        if [a for a in args if a.split('=')[0] == '--' + k] != [f'--{k}={v}']:
            raise SystemExit(f'{name}: check --{k}')
    if any(a.startswith('--policy_temporal') or 'temporal_ensemble' in a for a in args):
        raise SystemExit(f'{name}: temporal ensembling argument present')
    oe = [r for r in off if r.get('type') == 'episode']
    diag = [r for r in log if r.get('type') == 'attempt']
    if [r['episode'] for r in oe] != list(range(N)) or [r['attempt'] for r in diag] != list(range(N)):
        raise SystemExit(f'{name}: episodes / attempts not exactly 0..{N - 1}')
    for o, a in zip(oe, diag):
        if (o['status'], a['rollout_status']) not in [('succeeded', 'succeeded'), ('failed', 'timeout')]:
            raise SystemExit(f'{name}/{o["episode"]}: outcome mismatch {o["status"]} vs {a["rollout_status"]}')
    checks = dict(header=True, argv=True, episodes=N)
    rlog = os.path.join(cfg['dir'], 'rollout.log')
    text = open(rlog, errors='ignore').read()
    checks['attach_failed'] = text.count('[diag] attach failed')
    checks['diag_episode_lines'] = len(re.findall(r'\[diag\] episode \d+:', text))
    cfgj = json.load(open(os.path.join(cfg['dir'], 'pretrained_model', 'config.json')))
    checks['config'] = dict(n_action_steps=cfgj.get('n_action_steps'), chunk_size=cfgj.get('chunk_size'),
                            temporal_ensemble_coeff=cfgj.get('temporal_ensemble_coeff'))
    shas = {}
    for f in ('sha256_before.txt', 'sha256_after.txt'):
        p = os.path.join(cfg['dir'], f)
        if os.path.exists(p):
            shas[f] = dict(line.split()[::-1] for line in open(p) if line.strip())
    if len(shas) == 2:
        checks['changed_in_working_copy'] = sorted(k for k in shas['sha256_before.txt']
                                                   if shas['sha256_before.txt'][k] != shas['sha256_after.txt'].get(k))
    return head, oe, diag, checks


def tracks(name, oe, diag, official):
    eps = []
    for o, a in zip(oe, diag):
        rows = [p15.flat(t) for t in a['trace_full']]
        steps = [int(r[0]) for r in rows]
        if not steps or steps != list(range(1, a['steps'])):
            raise SystemExit(f'{name}/{o["episode"]}: incomplete trace_full')
        tr = p15.Track(steps, [r[1:4] for r in rows], [r[4:7] for r in rows], [r[7:10] for r in rows],
                       grip=[r[11] for r in rows], adelta=[r[13] for r in rows])
        eps.append(dict(model=name, ep=o['episode'], official=official, status=o['status'], steps=a['steps'],
                        diag_release=a.get('release_step'), lift=a.get('lift_step'), factors=o['factors'],
                        instruction=o['instruction'], label=a.get('label'), flags=a.get('flags'), tr=tr))
    return eps


def stall(tr, lift, R, thr_mm):
    if not lift:
        return {}
    hi = min(R - 1, tr.last) if R else tr.last
    best, cur, start, bstart = 0, 0, None, None
    for s in range(lift + 1, hi + 1):
        if not (tr.has(s) and tr.has(s - 1)):
            cur = 0
            continue
        if 1000 * math.dist(tr.at(tr.hand, s), tr.at(tr.hand, s - 1)) < thr_mm:
            if cur == 0:
                start = s
            cur += 1
            if cur > best:
                best, bstart = cur, start
        else:
            cur = 0
    out = dict(longest=best, start=bstart)
    if bstart:
        d = tr.at(tr.d, bstart)
        out.update(dz=d[2], cup_xy=round(math.hypot(d[0], d[1]), 1), aligned=p15.aligned(d))
    return out


def analyse(e):
    tr = e['tr']
    R = e['diag_release']
    if R != p15.open_cmd(tr, e['lift']):
        raise SystemExit(f"{e['model']}/{e['ep']}: diag release {R} != open command {p15.open_cmd(tr, e['lift'])}")
    ev = p15.events(tr, e['lift'], R)
    sens = {t: (p15.descent_onset(tr, e['lift'], R, t) if e['lift'] else None) for t in p15.THRS}
    seg = p15.segment(tr, ev) if e['lift'] else {}
    hs = p15.hold_slip(tr, e['lift'], R) if e['lift'] else {}
    bd = p15.boundaries(tr, e['lift'], R)
    succ = e['status'] == 'succeeded'
    excl = 'success' if succ else ('not lifted' if not e['lift'] else
                                    ('lifted, never aligned' if not ev.get('A') else 'aligned, failed'))

    def dclass(Dt):
        if not e['lift']:
            return 'not lifted'
        if not Dt:
            return 'D unknown'
        if not ev.get('A'):
            return 'never aligned'
        if Dt < ev['A']:
            return 'D before A'
        if not p15.aligned(tr.at(tr.d, Dt)):
            return 'misaligned before D'
        Ez = [x for x in (ev.get('Z'), (ev['R'] - 1) if ev.get('R') else None, tr.last) if x and x >= Dt]
        E = min(Ez) if Ez else tr.last
        if any(not p15.aligned(tr.at(tr.d, x)) for x in range(Dt + 1, E + 1) if tr.has(x)):
            return 'misaligned during descent'
        return 'aligned through descent'
    dcls = {t: dclass(sens[t]) for t in p15.THRS}
    unobs = []
    if succ and tr.last < e['steps']:
        unobs.append('success terminal frame unavailable')
    elif tr.last < e['steps']:
        unobs.append('timeout terminal frame unavailable')
    if e['lift'] and not ev.get('R'):
        unobs.append('open command not observed')
    if e['lift'] and not ev.get('D'):
        unobs.append('D not found')
    flags = []
    if ev.get('A') and ev.get('D'):
        if ev['D'] > ev['A'] and seg and not seg['aligned_D']:
            flags.append('misaligned before D')
        if seg and seg['misaligned_in_seg']:
            flags.append('misaligned during descent')
        if seg and seg['realigned_in_seg']:
            flags.append('realigned during descent')
    if ev.get('Z') and ev.get('R') and ev['Z'] > ev['R']:
        flags.append('entered band after open cmd')
    if ev.get('D') and ev.get('A') and ev['D'] < ev['A']:
        flags.append('D before A')
    b0, p0 = e['factors']['object_position']['blue_cup'], e['factors']['object_position']['pink_cup']
    # height over pink while aligned (P1 diagnostic): min dz during aligned steps in the hold window
    hi = min(R - 1, tr.last) if R else tr.last
    al_dz = [tr.at(tr.d, s)[2] for s in range(e['lift'] or 1, hi + 1) if e['lift'] and tr.has(s)
             and p15.aligned(tr.at(tr.d, s))]
    return dict(
        model=e['model'], ep=e['ep'], official=e['official'], status=e['status'], label=e['label'],
        diag_flags=e['flags'], exclusive=excl, steps=e['steps'], last_visible=tr.last,
        blue0=[round(v, 4) for v in b0[:2]], pink0=[round(v, 4) for v in p0[:2]],
        blue_on_image=('right' if p15.img_u(b0) > p15.img_u(p0) else 'left') + ' of pink',
        lift=e['lift'], A=ev.get('A'), X=ev.get('X'), B=ev.get('B'), X3=ev.get('X3'), B3=ev.get('B3'),
        D=ev.get('D'), D3=sens[3], D7=sens[7], Z=ev.get('Z'), Z_D=ev.get('Z_D'), R=ev.get('R'),
        D_class=dcls[5], D_class_3_5_7=[dcls[t] for t in p15.THRS], D_uncertain=len(set(dcls.values())) > 1,
        A_to_D=(ev['D'] - ev['A']) if ev.get('D') and ev.get('A') else None,
        steps_left_at_R=(LIMIT - ev['R']) if ev.get('R') else None,
        min_dz_while_aligned=min(al_dz) if al_dz else None,
        intervals=ev.get('intervals'), flags=flags, unobserved=unobs,
        stall01=stall(tr, e['lift'], R, 0.1), stall03=stall(tr, e['lift'], R, 0.3),
        boundaries=len(bd), **p15.loss_lag(ev.get('X')), seg=seg, hold=hs)


def cell_pairs():
    """Ordered (blue cell, pink cell) pair of a start and the training episodes per pair, per store."""
    import re as _re
    from decimal import Decimal
    from rdflib import RDF, Graph, Namespace
    sys.path.insert(0, os.path.join(REPO, 'packages/data_verification/src'))
    from data_verification.grid import lattice_index
    cp = Namespace('http://taica.course/cp/ontology#')
    spec_txt = open(os.path.join(REPO, 'my_specs/object_pose.ttl')).read()
    area = {}
    for cup in ('blue_cup', 'pink_cup'):
        blk = spec_txt.split(f'spec:{cup}_area a cp:AreaConfiguration')[1].split(' .\n')[0]
        v = {k: Decimal(n) for k, n in _re.findall(r'cp:(area[XY]M(?:in|ax)) ([\d.]+)', blk)}
        area[cup] = (v['areaXMin'], v['areaXMax'], v['areaYMin'], v['areaYMax'])

    def cell(cup, x, y):
        x0, x1, y0, y1 = area[cup]
        i, j = lattice_index(Decimal(str(x)), x0, x1, 3), lattice_index(Decimal(str(y)), y0, y1, 3)
        return (i, j) if 0 <= i < 3 and 0 <= j < 3 else None

    counts = {}
    for store in ('cup_v78_c2_act', 'cup_v5_eval'):
        g = Graph().parse(os.path.join(REPO, 'stores', store, 'dataset.ttl'))
        c = {}
        for ep in g.subjects(RDF.type, cp.Episode):
            if g.value(ep, cp['index']) is None or '/episode/' not in str(ep):
                continue
            pos = {}
            for obj in g.objects(ep, cp.hasTaskObject):
                pt = g.value(obj, cp.hasPosition)
                pos[str(g.value(obj, cp.name))] = (float(g.value(pt, cp.positionX)), float(g.value(pt, cp.positionY)))
            if set(pos) == {'blue_cup', 'pink_cup'}:
                k = (cell('blue_cup', *pos['blue_cup']), cell('pink_cup', *pos['pink_cup']))
                if None not in k:
                    c[k] = c.get(k, 0) + 1
        counts[store] = c
    return cell, counts


def main():
    runs, rows, checks = {}, [], {}
    for name, cfg in RUNS.items():
        head, oe, diag, ck = validate(name, cfg)
        checks[name] = ck
        runs[name] = tracks(name, oe, diag, cfg['official'])
    pairs = []
    for a, b in zip(runs['V7.8-C2'], runs['V5']):
        same = (a['factors'], a['instruction']) == (b['factors'], b['instruction'])
        pairs.append(dict(ep=a['ep'], matched=same, v78=a['status'], v5=b['status']))
    for name in RUNS:
        rows += [analyse(e) for e in runs[name]]
    cell, pc = cell_pairs()
    for r in rows:
        k = (cell('blue_cup', *r['blue0']), cell('pink_cup', *r['pink0']))
        r['cell_pair'] = [list(x) if x else None for x in k]
        r['train_pair_v78'] = pc['cup_v78_c2_act'].get(k, 0) if None not in k else None
        r['train_pair_v5'] = pc['cup_v5_eval'].get(k, 0) if None not in k else None
    matched = [p for p in pairs if p['matched']]
    cells = {k: 0 for k in ('both', 'only_v78', 'only_v5', 'neither')}
    for p in matched:
        cells[{(True, True): 'both', (True, False): 'only_v78', (False, True): 'only_v5',
               (False, False): 'neither'}[(p['v78'] == 'succeeded', p['v5'] == 'succeeded')]] += 1
    by_model = {}
    for name in RUNS:
        rs = [r for r in rows if r['model'] == name]
        s = sum(r['status'] == 'succeeded' for r in rs)
        by_model[name] = dict(n=len(rs), successes=s, wilson95=p15.wilson95(s, len(rs)),
                              lifted=sum(bool(r['lift']) for r in rs), A=sum(bool(r['A']) for r in rs),
                              X=sum(bool(r['X']) for r in rs), B=sum(bool(r['B']) for r in rs),
                              D=sum(bool(r['D']) for r in rs), Z=sum(bool(r['Z']) for r in rs),
                              R=sum(bool(r['R']) for r in rs),
                              exclusive={k: sum(r['exclusive'] == k for r in rs) for k in
                                         ('success', 'not lifted', 'lifted, never aligned', 'aligned, failed')})
    summary = dict(seed=SEED, rounds=N, eval_sha256=p15.EVAL_SHA, checks=checks, pairs=pairs, paired_cells=cells,
                   by_model=by_model, note='development short test; not part of P4; 5 episodes cannot separate models',
                   rows=rows)
    os.makedirs(OUT, exist_ok=True)
    p15.write_rows(os.path.join(OUT, 'p3c_episodes.csv'), rows)
    with open(os.path.join(OUT, 'p3c_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1, allow_nan=False)
    print('checks:', json.dumps(checks, ensure_ascii=False))
    print('pairs:', pairs, '| cells', cells)
    for name, v in by_model.items():
        print(name, {k: v[k] for k in v if k != 'wilson95'}, 'wilson95', [round(x, 3) for x in v['wilson95']])
    print(f'{"model":8s} ep status    excl                    lift    A    X    B    D   D3   D7    Z    R  left  '
          f'minDZal  stall0.1(dz,xy)      D_class')
    f = lambda v: '   —' if v is None else f'{v:4d}'
    for r in rows:
        st1 = r['stall01']
        print(f"{r['model']:8s} {r['ep']}  {r['status']:9s} {r['exclusive']:22s} {f(r['lift'])} {f(r['A'])} {f(r['X'])} "
              f"{f(r['B'])} {f(r['D'])} {f(r['D3'])} {f(r['D7'])} {f(r['Z'])} {f(r['R'])} {f(r['steps_left_at_R'])}  "
              f"{str(r['min_dz_while_aligned']):>7s}  {st1.get('longest', '—')}@{st1.get('start')} "
              f"({st1.get('dz')},{st1.get('cup_xy')})  {r['D_class']}{' (uncertain)' if r['D_uncertain'] else ''} "
              f"{'; '.join(r['flags'] + r['unobserved'])}")
    for r in rows:
        if r['model'] == 'V7.8-C2':
            print(f"ep {r['ep']} cells {r['cell_pair']} training episodes with this pair: V7.8-C2 {r['train_pair_v78']}, "
                  f"V5 {r['train_pair_v5']}")
    print('wrote', OUT)


if __name__ == '__main__':
    main()
