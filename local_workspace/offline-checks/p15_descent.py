"""P1.5 (handoff §3.1.3): offline event analysis of the E50 rollouts (V5 checkpoints, h100, seed 42) and the
V5 demonstrations. Reads existing files only; no simulator.

usage (workspace root): physical-ai26-course-project/.venv/bin/python -I offline-checks/p15_descent.py [batch]

Inputs
  physical-ai26-course-project/outputs/v5_ckpt_dev/<batch>/<ckpt>/{<ts>.jsonl, diag.jsonl}
  diagnostics/cup_v5_eval.jsonl (50 V5 demonstrations, sm_log rows: total, phase, ref, hand, blue, pink)
Outputs (experiment_records/ for b1, experiment_records/b2/ for the separate 30-pair replication)
  p15_episodes.csv   one row per rollout episode (25 for b1, 60 for b2), events, segment measures, flags, file names
  p15_demos.csv      one row per demonstration (50), same events where defined
  p15_summary.json   counts, sensitivity of D (3/5/7 mm), boundary statistics, demo distributions

Definitions (handoff §3.1.3, A/B; episodes and steps as recorded in trace_full, steps from 1)
  d = blue root - pink root in mm, rounded to 0.1 mm before any test. aligned: |dx| <= 20 and |dy| <= 20.
  lift  = diag lift_step. R = first step after lift whose gripper command changes from negative to nonnegative (open command).
  window W = [lift, min(R - 1, last visible)]; A = first aligned step in W; X = first non-aligned step after A in W;
  B = first aligned step after X in W. X3 / B3: same with 3 consecutive steps. Aligned intervals listed in W.
  Z = after A (searched to the end of the trace, past R): first step with 80 <= dz <= 100 whose previous step had
      dz > 100. Z_D = same rule searched from D (used when D < A or A missing).
  D = descent onset of the hand (world Z): after lift, after dz first exceeded 100 and after the blue-pink XY
      distance first fell to <= 60 mm, the first 10-step window [t, t+10] that ends before R with hand drop
      z[t] - z[t+10] >= thr mm and >= 8 of the 10 one-step changes downward. D = t. thr 5 mm (3 and 7 checked).
  Along/lateral: u = unit horizontal vector from blue to pink at the lift step; along = d_xy . u (positive = blue
      past pink), lateral = u x d_xy.
  Segment: D -> E, E = earliest of Z, R - 1, last visible step. Net change and max |value| of dx, dy, along,
      lateral; hand and blue horizontal displacement over the segment.
  Image side: front camera of eval/cup_stacking_eval.py (pos 7.80362, 6.78599, 1.1197; quat w,x,y,z 0.37025,
      0.37025, -0.60242, -0.60242; OpenGL). Horizontal image coordinate = (p - c).right / (p - c).forward.
      Image right = world (-0.452, -0.892, 0): world +X moves a point away from the camera and slightly left.
  Action chunks: with h100 the policy infers at steps 1, 101, 201, ...; boundaries b = 101, 201, ....
"""
import csv
import glob
import json
import math
import os
import statistics as st
import sys

WS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
REPO = os.path.join(WS, 'physical-ai26-course-project')
OUT = os.path.join(WS, 'experiment_records')
ORDER = ['011234', '022468', '033702', '044936', '056170']
CAM_C = (7.80362, 6.78599, 1.1197)
CAM_Q = (0.37025, 0.37025, -0.60242, -0.60242)
THRS = (3, 5, 7)
PAIR = ('044936', '056170')
BATCHES = {'b1': (42, 5, ORDER), 'b2': (20261219, 30, PAIR)}
EVAL_SHA = '5e9afa822474f600885af7c8a79fa6d0b5988bf34450e8aca6e582d06f6b83cf'


def cam_axes():
    w, x, y, z = CAM_Q
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    R = [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
    right = [R[i][0] for i in range(3)]
    fwd = [-R[i][2] for i in range(3)]
    return right, fwd


RIGHT, FWD = cam_axes()


def img_u(p):
    d = [p[i] - CAM_C[i] for i in range(3)]
    return sum(a * b for a, b in zip(d, RIGHT)) / sum(a * b for a, b in zip(d, FWD))


def r1(v):
    return round(v * 1000, 1)


def jl(p):
    with open(p) as src:
        return [json.loads(line) for line in src if line.strip()]


def flat(t):
    out = []
    for v in t:
        out.extend(v if isinstance(v, list) else [v])
    return out


def aligned(d):
    return abs(d[0]) <= 20 and abs(d[1]) <= 20


def first(cond, lo, hi):
    for t in range(lo, hi + 1):
        if cond(t):
            return t
    return None


def first_run(cond, lo, hi, k=3):
    for t in range(lo, hi - k + 2):
        if all(cond(s) for s in range(t, t + k)):
            return t
    return None


class Track:
    """Per-step arrays indexed by step number (1-based) for one episode or demonstration."""

    def __init__(self, steps, hand, blue, pink, grip=None, adelta=None):
        self.steps = steps
        self.idx = {s: i for i, s in enumerate(steps)}
        self.hand, self.blue, self.pink = hand, blue, pink
        self.grip, self.adelta = grip, adelta
        self.d = [(r1(b[0] - p[0]), r1(b[1] - p[1]), r1(b[2] - p[2])) for b, p in zip(blue, pink)]
        self.first, self.last = steps[0], steps[-1]

    def at(self, arr, s):
        return arr[self.idx[s]]

    def has(self, s):
        return s in self.idx


def events(tr, lift, R, thr=5):
    """All event steps for one track; R may be None (no open command seen)."""
    e = dict(lift=lift, R=R)
    if not lift:
        return e
    hi = (R - 1) if R else tr.last
    hi = min(hi, tr.last)
    al = lambda s: tr.has(s) and aligned(tr.at(tr.d, s))
    nal = lambda s: tr.has(s) and not aligned(tr.at(tr.d, s))
    e['A'] = first(al, lift, hi)
    e['X'] = first(nal, e['A'] + 1, hi) if e['A'] else None
    e['B'] = first(al, e['X'] + 1, hi) if e['X'] else None
    e['X3'] = first_run(nal, e['A'] + 1, hi) if e['A'] else None
    e['B3'] = first_run(al, e['X3'] + 1, hi) if e['X3'] else None
    ivs, cur = [], None
    for s in range(lift, hi + 1):
        if al(s):
            cur = cur or s
        elif cur:
            ivs.append((cur, s - 1))
            cur = None
    if cur:
        ivs.append((cur, hi))
    e['intervals'] = ivs

    def zfrom(s0):
        if s0 is None:
            return None
        for s in range(max(s0, tr.first + 1), tr.last + 1):
            if tr.has(s) and tr.has(s - 1):
                z, zp = tr.at(tr.d, s)[2], tr.at(tr.d, s - 1)[2]
                if 80 <= z <= 100 and zp > 100:
                    return s
        return None
    e['Z'] = zfrom(e['A'])
    e['D'] = descent_onset(tr, lift, R, thr)
    e['Z_D'] = zfrom(e['D'])
    return e


def descent_onset(tr, lift, R, thr):
    hi = (R - 1) if R else tr.last
    hi = min(hi, tr.last)
    up = first(lambda s: tr.has(s) and tr.at(tr.d, s)[2] > 100, lift, hi)
    if up is None:
        return None
    near = first(lambda s: tr.has(s) and math.hypot(*tr.at(tr.d, s)[:2]) <= 60, up, hi)
    if near is None:
        return None
    for t in range(near, hi - 10 + 1):
        if not all(tr.has(s) for s in range(t, t + 11)):
            continue
        z = [1000 * tr.at(tr.hand, s)[2] for s in range(t, t + 11)]
        down = sum(b < a for a, b in zip(z, z[1:]))
        if round(z[0] - z[-1], 6) >= thr and down >= 8:
            return t
    return None


def along_lat(tr, lift):
    b, p = tr.at(tr.blue, lift), tr.at(tr.pink, lift)
    v = (p[0] - b[0], p[1] - b[1])
    n = math.hypot(*v)
    u = (v[0] / n, v[1] / n)
    return lambda d: (round(d[0] * u[0] + d[1] * u[1], 1), round(-d[0] * u[1] + d[1] * u[0], 1))


def segment(tr, e):
    D = e.get('D')
    if not D:
        return {}
    ends = [s for s in (e.get('Z_D') if (e.get('A') is None or D < e['A']) else e.get('Z'),
                        (e['R'] - 1) if e.get('R') else None, tr.last) if s]
    E = min(s for s in ends if s >= D) if any(s >= D for s in ends) else None
    if E is None:
        return {}
    al = along_lat(tr, e['lift'])
    rng = [s for s in range(D, E + 1) if tr.has(s)]
    dd = [tr.at(tr.d, s) for s in rng]
    allat = [al(d) for d in dd]
    hD, hE = tr.at(tr.hand, D), tr.at(tr.hand, E)
    bD, bE = tr.at(tr.blue, D), tr.at(tr.blue, E)
    pD, pE = tr.at(tr.pink, D), tr.at(tr.pink, E)
    return dict(E=E, steps=E - D,
                dx_D=dd[0][0], dy_D=dd[0][1], dz_D=dd[0][2], along_D=allat[0][0], lat_D=allat[0][1],
                ddx=round(dd[-1][0] - dd[0][0], 1), ddy=round(dd[-1][1] - dd[0][1], 1),
                dalong=round(allat[-1][0] - allat[0][0], 1), dlat=round(allat[-1][1] - allat[0][1], 1),
                max_abs_dx=max(abs(d[0]) for d in dd), max_along=max(a[0] for a in allat),
                hand_dxy=round(1000 * math.hypot(hE[0] - hD[0], hE[1] - hD[1]), 1),
                hand_dx=round(1000 * (hE[0] - hD[0]), 1), blue_dx=round(1000 * (bE[0] - bD[0]), 1),
                pink_dxy=round(1000 * math.hypot(pE[0] - pD[0], pE[1] - pD[1]), 1),
                hand_dz=round(1000 * (hE[2] - hD[2]), 1), aligned_D=aligned(dd[0]),
                misaligned_in_seg=aligned(dd[0]) and any(not aligned(d) for d in dd[1:]),
                realigned_in_seg=(not aligned(dd[0])) and any(aligned(d) for d in dd[1:]))


def hold_slip(tr, lift, R):
    hi = (R - 1) if R else tr.last
    hi = min(hi, tr.last)
    rng = [s for s in range(lift, hi + 1) if tr.has(s)]
    if not rng:
        return {}
    m = min(rng, key=lambda s: math.hypot(*tr.at(tr.d, s)[:2]))
    hm, he = tr.at(tr.hand, m), tr.at(tr.hand, hi)
    bm, be = tr.at(tr.blue, m), tr.at(tr.blue, hi)
    pm, pe = tr.at(tr.pink, m), tr.at(tr.pink, hi)
    al = along_lat(tr, lift)
    # Translation of the hand relative to the blue root, in world coordinates.
    # Endpoint net change can miss transient excursions. Neither measures rotation.
    offsets = {s: tuple(1000 * (h - b) for h, b in zip(tr.at(tr.hand, s), tr.at(tr.blue, s))) for s in rng}

    def xy_change(start, step):
        return math.dist(offsets[start][:2], offsets[step][:2])

    peak = max(rng, key=lambda s: xy_change(lift, s))
    late = max((s for s in rng if s >= m), key=lambda s: xy_change(m, s))
    out = dict(min_xy_step=m, min_xy=round(math.hypot(*tr.at(tr.d, m)[:2]), 1),
               hand_dxy=round(1000 * math.hypot(he[0] - hm[0], he[1] - hm[1]), 1),
               blue_dxy=round(1000 * math.hypot(be[0] - bm[0], be[1] - bm[1]), 1),
               hand_rel_blue_change=round(xy_change(m, hi), 1),
               end_step=hi, peak_rel_xy_mm=round(xy_change(lift, peak), 3), peak_rel_xy_step=peak,
               peak_rel_z_mm=round(max(abs(offsets[s][2] - offsets[lift][2]) for s in rng), 3),
               peak_rel_xy_from_min_mm=round(xy_change(m, late), 3), peak_rel_xy_from_min_step=late,
               along_end=al(tr.at(tr.d, hi))[0], lateral_end=al(tr.at(tr.d, hi))[1],
               pink_dxy=round(1000 * math.hypot(pe[0] - pm[0], pe[1] - pm[1]), 1),
               max_along_hold=max(al(tr.at(tr.d, s))[0] for s in rng),
               d_before_R=tr.at(tr.d, hi))
    if R and tr.has(R):
        out['d_at_R'] = tr.at(tr.d, R)
    out['d_last'] = tr.at(tr.d, tr.last)
    return out


def loss_lag(x):
    """First observed loss relative to the latest h100 refresh, including partial windows."""
    lag = (x - 1) % 100 if x is not None and x >= 101 else None
    return dict(X_lag=lag, X_b0_9=None if lag is None else lag <= 9,
                X_b1_10=None if lag is None else 1 <= lag <= 10)


def boundaries(tr, lift, R):
    """Complete [b-10,b+9] windows only. Controls are steps in the same observed hold."""
    if tr.adelta is None or not lift:
        return []
    hi = min(R - 1, tr.last) if R else tr.last
    refresh = range(101, hi + 11, 100)
    ctrl = sorted(tr.at(tr.adelta, s) for s in range(lift, hi + 1)
                  if tr.has(s) and all(abs(s - b) > 10 for b in refresh))
    res = []
    for b in refresh:
        if b - 10 < lift or b + 9 > hi or not all(tr.has(s) for s in range(b - 10, b + 10)):
            continue
        pre = max(tr.at(tr.adelta, s) for s in range(b - 10, b))
        post = max(tr.at(tr.adelta, s) for s in range(b, b + 10))
        item = dict(b=b, ad_at_b=tr.at(tr.adelta, b), pre_max=pre, post_max=post, ctrl_n=len(ctrl),
                    ctrl_median=st.median(ctrl) if ctrl else None,
                    ctrl_p95=ctrl[int(.95 * (len(ctrl) - 1))] if ctrl else None)
        for name, arr in [('hand', tr.hand), ('blue', tr.blue)]:
            for part, start in [('pre', b - 10), ('post', b)]:
                item[f'{name}_{part}'] = round(1000 * math.dist(tr.at(arr, start)[:2],
                                                               tr.at(arr, start + 9)[:2]), 1)
        res.append(item)
    return res


def validate_run(batch, ck, off, log, reference):
    seed, n, checkpoints = BATCHES[batch]
    head = off[0]
    expected = dict(type='header', task='Public-CupStacking-Eval-v0', seed=seed, num_envs=1,
                    episode_length_s=20, eval_sha256=EVAL_SHA)
    suffix = f'/v5_ckpt_dev/{batch}/{ck}/pretrained_model'
    if (ck not in checkpoints or not head.get('checkpoint', '').endswith(suffix)
            or any(head.get(k) != v for k, v in expected.items())):
        raise ValueError(f'{batch}/{ck}: official setup mismatch')
    args = log[0]['argv']
    for k, v in dict(seed=seed, eval_rounds=n, num_envs=1, policy_action_horizon=100,
                     policy_type='lerobot-act', policy_checkpoint_path=head['checkpoint']).items():
        if [a for a in args if a.split('=')[0] == '--' + k] != [f'--{k}={v}']:
            raise ValueError(f'{batch}/{ck}: check --{k}')
    oe = [r for r in off if r.get('type') == 'episode']
    diag = [r for r in log if r.get('type') == 'attempt']
    for records, key in [(oe, 'episode'), (diag, 'attempt')]:
        if [r[key] for r in records] != list(range(n)):
            raise ValueError(f'{batch}/{ck}: missing, duplicate or unordered {key}, expected 0..{n-1}')
    for o, a in zip(oe, diag):
        i = o['episode']
        if (o['status'], a['rollout_status']) not in [('succeeded', 'succeeded'), ('failed', 'timeout')]:
            raise ValueError(f'{batch}/{ck}/{i}: outcome mismatch')
        factors = o['factors']
        if not factors.get('lighting') or not o['instruction'] or not all(
                cup in factors['object_position'] for cup in ('blue_cup', 'pink_cup')):
            raise ValueError(f'{batch}/{ck}/{i}: incomplete scenario')
        scenario = (factors, o['instruction'])
        if reference.setdefault(i, scenario) != scenario:
            raise ValueError(f'{batch}/{ck}/{i}: scenario mismatch')
    return oe, diag


def rollout_tracks(batch):
    eps = []
    reference = {}
    for ck in BATCHES[batch][2]:
        run = os.path.join(REPO, 'outputs/v5_ckpt_dev', batch, ck)
        offs = glob.glob(os.path.join(run, '20*.jsonl'))
        if len(offs) != 1:
            raise ValueError(f'{run}: expected one official JSONL, found {len(offs)}')
        off = jl(offs[0])
        head = off[0]
        oe, diag = validate_run(batch, ck, off, jl(os.path.join(run, 'diag.jsonl')), reference)
        for o, a in zip(oe, diag):
            rows = [flat(t) for t in a['trace_full']]
            steps = [int(r[0]) for r in rows]
            if not steps or steps != list(range(1, a['steps'])):
                raise ValueError(f"{ck}/{o['episode']}: incomplete trace_full")
            tr = Track(steps, [r[1:4] for r in rows], [r[4:7] for r in rows], [r[7:10] for r in rows],
                       grip=[r[11] for r in rows], adelta=[r[13] for r in rows])
            eps.append(dict(batch=batch, ckpt=ck, ep=o['episode'], official=os.path.basename(offs[0]),
                            eval_sha=head['eval_sha256'][:10], status=o['status'], steps=a['steps'],
                            diag_release=a.get('release_step'), lift=a.get('lift_step'), factors=o['factors'], tr=tr))
    return eps


def open_cmd(tr, lift):
    if not lift:
        return None
    # trace_full rounds tiny negative commands to -0.0 (022468/0, step 863).
    def closed(s):
        return math.copysign(1, tr.at(tr.grip, s)) < 0
    return first(lambda s: tr.has(s) and tr.has(s - 1) and not closed(s) and closed(s - 1),
                 lift + 1, tr.last)


def demo_tracks():
    out = []
    for r in jl(os.path.join(WS, 'diagnostics/cup_v5_eval.jsonl')):
        if r.get('type') != 'attempt' or not r.get('sm_log'):
            continue
        log = r['sm_log']
        steps = [int(x[0]) for x in log]
        if steps != list(range(steps[0], steps[0] + len(steps))):
            continue
        tr = Track(steps, [x[5:8] for x in log], [x[8:11] for x in log], [x[11:14] for x in log])
        ph = {}
        for x in log:
            ph.setdefault(x[1], int(x[0]))
        out.append(dict(attempt=r['attempt'], lift=r.get('lift_step'), R=ph.get(6), place=ph.get(5),
                        tr=tr, success=r.get('eval_success')))
    return out


def wilson95(successes, n):
    if not n:
        return None
    z = st.NormalDist().inv_cdf(.975)
    p = successes / n
    center = (p + z*z / (2*n)) / (1 + z*z/n)
    width = z * math.sqrt((p*(1-p) + z*z/(4*n)) / n) / (1 + z*z/n)
    return [max(0, center - width), min(1, center + width)]


def counts(rows):
    result = {k: sum(r[k] is not None for r in rows) for k in ('lift', 'A', 'X', 'B', 'X3', 'B3', 'D', 'Z', 'R')}
    result.update(n=len(rows), successes=sum(r['status'] == 'succeeded' for r in rows),
                  successes_after_B=sum(r['status'] == 'succeeded' and r['B'] is not None for r in rows),
                  X_with_lag=sum(r['X_lag'] is not None for r in rows),
                  timing_unstable=sum(r['D_timing_unstable'] for r in rows),
                  class_sensitive=sum(r['D_uncertain'] for r in rows))
    for key in ('X_b0_9', 'X_b1_10'):
        result[key] = sum(r[key] is True for r in rows)
    return result


def paired(rows):
    """Caller has already verified the full set of paired scenarios."""
    a, b = [[r for r in rows if r['ckpt'] == ck] for ck in PAIR]
    cells = {'both': 0, 'only_044936': 0, 'only_056170': 0, 'neither': 0}
    common = []
    for x, y in zip(a, b, strict=True):
        if x['ep'] != y['ep']:
            raise ValueError('pair order mismatch')
        win = (x['status'] == 'succeeded', y['status'] == 'succeeded')
        key = {(True, True): 'both', (True, False): 'only_044936',
               (False, True): 'only_056170', (False, False): 'neither'}[win]
        cells[key] += 1
        if x['A'] is not None and y['A'] is not None:
            common.append(x['ep'])
    u, v = cells['only_044936'], cells['only_056170']
    discordant = u + v
    tail = sum(math.comb(discordant, i) for i in range(min(u, v) + 1)) / 2**discordant
    intervals = {ck: wilson95(sum(r['status'] == 'succeeded' for r in group), len(group))
                 for ck, group in zip(PAIR, (a, b))}
    return dict(n=len(a), **cells, wilson95=intervals, delta=(u - v) / len(a), mcnemar_two_sided=min(1, 2 * tail),
                both_aligned_episodes=common, both_aligned_counts={
                    ck: counts([r for r in group if r['ep'] in common]) for ck, group in zip(PAIR, (a, b))})


def write_rows(path, records):
    flat_rows = []
    for r in records:
        row = {k: v for k, v in r.items() if k not in ('seg', 'hold')}
        for key in ('seg', 'hold'):
            row.update({f'{key}_{k}': v for k, v in r.get(key, {}).items()})
        flat_rows.append({k: json.dumps(v) if isinstance(v, (list, tuple, dict)) else v for k, v in row.items()})
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in flat_rows for k in row)))
        writer.writeheader()
        writer.writerows(flat_rows)


def main():
    batch = sys.argv[1] if len(sys.argv) > 1 else 'b1'
    if batch not in BATCHES or len(sys.argv) > 2:
        raise SystemExit('usage: p15_descent.py [b1|b2]')
    eps = rollout_tracks(batch)
    rows, sens = [], {t: {} for t in THRS}
    allb = []
    for e in eps:
        tr = e['tr']
        R = e['diag_release']  # recorded before command rounding
        if R != open_cmd(tr, e['lift']):
            raise ValueError(f"{e['ckpt']}/{e['ep']}: verify raw vs rounded release timing")
        ev = events(tr, e['lift'], R)
        for t in THRS:
            sens[t][f"{e['ckpt']}/{e['ep']}"] = descent_onset(tr, e['lift'], R, t) if e['lift'] else None
        seg = segment(tr, ev) if e['lift'] else {}
        hs = hold_slip(tr, e['lift'], R) if e['lift'] else {}
        bd = boundaries(tr, e['lift'], R)
        allb += [dict(ckpt=e['ckpt'], ep=e['ep'], **x) for x in bd]
        b0, p0 = e['factors']['object_position']['blue_cup'], e['factors']['object_position']['pink_cup']
        succ = e['status'] == 'succeeded'
        excl = 'success' if succ else ('not lifted' if not e['lift'] else
                                        ('lifted, never aligned' if not ev.get('A') else 'aligned, failed'))
        early = succ and tr.last < e['steps']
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
        unobs = []
        if early:
            unobs.append('success terminal frame unavailable')
        elif tr.last < e['steps']:
            unobs.append('timeout terminal frame unavailable')
        if e['lift'] and not ev.get('R'):
            unobs.append('open command not observed')
        if e['lift'] and not ev.get('D'):
            unobs.append('D not found')
        def dclass(Dt):
            if not e['lift']:
                return 'not lifted'
            if not Dt:
                return 'D unknown'
            if not ev.get('A'):
                return 'never aligned'
            if Dt < ev['A']:
                return 'D before A'
            al_D = aligned(tr.at(tr.d, Dt))
            if not al_D:
                return 'misaligned before D'
            Ez = [x for x in (ev.get('Z'), (ev['R'] - 1) if ev.get('R') else None, tr.last) if x and x >= Dt]
            E = min(Ez) if Ez else tr.last
            if any(not aligned(tr.at(tr.d, x)) for x in range(Dt + 1, E + 1) if tr.has(x)):
                return 'misaligned during descent'
            return 'aligned through descent'
        dcls = {t: dclass(sens[t][f"{e['ckpt']}/{e['ep']}"]) for t in THRS}
        rows.append(dict(
            **loss_lag(ev.get('X')), D_class=dcls[5], D_uncertain=len(set(dcls.values())) > 1, D_class_3_5_7=[dcls[t] for t in THRS],
            A_to_D=(ev['D'] - ev['A']) if ev.get('D') and ev.get('A') else None,
            batch=batch, ckpt=e['ckpt'], ep=e['ep'], official=e['official'], eval_sha=e['eval_sha'], status=e['status'],
            exclusive=excl, steps=e['steps'], last_visible=tr.last,
            blue0=[round(v, 4) for v in b0[:2]], pink0=[round(v, 4) for v in p0[:2]],
            d0_mm=[round(1000 * (b0[0] - p0[0]), 1), round(1000 * (b0[1] - p0[1]), 1)],
            blue_on_image=('right' if img_u(b0) > img_u(p0) else 'left') + ' of pink',
            lift=e['lift'], A=ev.get('A'), X=ev.get('X'), B=ev.get('B'), X3=ev.get('X3'), B3=ev.get('B3'),
            D=ev.get('D'), Z=ev.get('Z'), Z_D=ev.get('Z_D'), R=ev.get('R'), diag_release=e['diag_release'],
            intervals=ev.get('intervals'), dX_at_Z=(tr.at(tr.d, ev['Z'])[0] if ev.get('Z') else None),
            aligned_at_Z=aligned(tr.at(tr.d, ev['Z'])) if ev.get('Z') else None,
            seg=seg, hold=hs, flags=flags, unobserved=unobs,
            D3=sens[3][f"{e['ckpt']}/{e['ep']}"], D7=sens[7][f"{e['ckpt']}/{e['ep']}"]))

    # ---- demonstrations -------------------------------------------------------------------------------
    demos = []
    for d in demo_tracks():
        tr = d['tr']
        ev = events(tr, d['lift'], d['R'])
        seg = segment(tr, ev)
        demos.append(dict(attempt=d['attempt'], lift=d['lift'], place_phase=d['place'], R=d['R'],
                          A=ev.get('A'), X=ev.get('X'), B=ev.get('B'), D=ev.get('D'), Z=ev.get('Z'),
                          D3=descent_onset(tr, d['lift'], d['R'], 3), D7=descent_onset(tr, d['lift'], d['R'], 7),
                          seg=seg, intervals=ev.get('intervals')))

    if len(demos) != 50 or len({d['attempt'] for d in demos}) != 50:
        raise ValueError('expected 50 distinct V5 demonstrations with continuous logs')
    # ---- print ---------------------------------------------------------------------------------------
    print('front camera: image right = world', [round(v, 3) for v in RIGHT], '; forward =', [round(v, 3) for v in FWD])
    print(f'{"ckpt":7s} ep {"excl":22s} side        lift    A    X    B    D    Z   R   dX@Z  dx_D  ddx  hand_dx  flags')
    for r in rows:
        s = r['seg']
        f = lambda v: '   —' if v is None else f'{v:4d}'
        g = lambda v: '    —' if v is None else f'{v:+5.1f}'
        print(f"{r['ckpt']:7s} {r['ep']}  {r['exclusive']:22s} {r['blue_on_image'][:5]:5s}  {f(r['lift'])} {f(r['A'])} {f(r['X'])} "
              f"{f(r['B'])} {f(r['D'])} {f(r['Z'])} {f(r['R'])} {g(r['dX_at_Z'])} {g(s.get('dx_D'))} {g(s.get('ddx'))} "
              f"{g(s.get('hand_dx'))}  {'; '.join(r['flags'])} {'; '.join(r['unobserved'])}")
    lifted = [r for r in rows if r['lift']]
    alg = [r for r in rows if r['A']]
    mis = [r for r in alg if r['X']]
    rec = [r for r in mis if r['B']]
    excl = {}
    for r in rows:
        excl[r['exclusive']] = excl.get(r['exclusive'], 0) + 1
    flips = [k for k in sens[5] if len({sens[3][k] is None, sens[5][k] is None, sens[7][k] is None}) > 1 or
             (sens[5][k] and sens[3][k] and sens[7][k] and max(sens[3][k], sens[5][k], sens[7][k]) - min(sens[3][k], sens[5][k], sens[7][k]) > 30)]
    print('exclusive:', excl, '| lifted', len(lifted), 'aligned', len(alg), 'misaligned after A', len(mis),
          'realigned', len(rec))
    print('flag counts:', {f: sum(f in r['flags'] for r in rows) for f in
                           ['misaligned before D', 'misaligned during descent', 'realigned during descent',
                            'entered band after open cmd', 'D before A']})
    print('D sensitivity (3/5/7 mm) unstable episodes:', flips)
    fails = [r for r in rows if r['exclusive'] == 'aligned, failed']
    cls = {}
    for r in fails:
        k = r['D_class'] + (' (uncertain)' if r['D_uncertain'] else '')
        cls[k] = cls.get(k, 0) + 1
    print('aligned-but-failed by D class at 5 mm:', cls)
    print('A->D steps (rollouts with both):', sorted(r['A_to_D'] for r in rows if r['A_to_D'] is not None))
    side = {}
    for r in rows:
        if r['ckpt'] == BATCHES[batch][2][0]:
            side[r['blue_on_image']] = side.get(r['blue_on_image'], 0) + 1
    print('starts by image side:', side)
    for r in rows:
        r['D_timing_unstable'] = f"{r['ckpt']}/{r['ep']}" in flips
    totals = counts(rows)
    by_ckpt = {ck: counts([r for r in rows if r['ckpt'] == ck]) for ck in BATCHES[batch][2]}
    ratio = [x['ad_at_b'] / x['ctrl_median'] for x in allb if x['ctrl_median']]
    eligible = [x for x in allb if x['ctrl_p95'] is not None]
    chunks = dict(complete=len(allb), with_controls=len(eligible),
                  above_p95=sum(x['ad_at_b'] > x['ctrl_p95'] for x in eligible),
                  ratio_n=len(ratio), ratio_median=st.median(ratio) if ratio else None,
                  ratio_range=[min(ratio), max(ratio)] if ratio else None)
    print('observed events:', totals, 'complete boundary windows:', chunks)
    # demos
    dD = [d for d in demos if d['D']]
    print(f'demos: {len(demos)} with sm_log; D found {len(dD)}; aligned before D {sum(bool(d["A"]) and d["A"] < d["D"] for d in dD)}; '
          f'misaligned after A {sum(bool(d["X"]) for d in demos)}')
    if dD:
        q = lambda v: (round(min(v), 1), round(st.median(v), 1), round(max(v), 1))
        print('  demo |dx|,|dy| at D (min/med/max):', q([abs(d['seg']['dx_D']) for d in dD if d['seg']]),
              q([abs(d['seg']['dy_D']) for d in dD if d['seg']]))
        print('  demo net |ddx| D->E:', q([abs(d['seg']['ddx']) for d in dD if d['seg']]),
              ' max |dx| D->E:', q([d['seg']['max_abs_dx'] for d in dD if d['seg']]))
        print('  demo A->D steps:', q([d['D'] - d['A'] for d in dD if d['A']]), ' D vs place-phase start:',
              q([d['D'] - d['place_phase'] for d in dD if d['place_phase']]))
        print('  demo D 3/5/7 mm spread (steps):', q([max(d['D3'], d['D'], d['D7']) - min(d['D3'], d['D'], d['D7'])
                                                  for d in dD if d['D3'] and d['D7']]))
    # ---- write ---------------------------------------------------------------------------------------
    out = OUT if batch == 'b1' else os.path.join(OUT, batch)
    os.makedirs(out, exist_ok=True)
    summary = dict(batch=batch, seed=BATCHES[batch][0], eval_sha256=EVAL_SHA,
                   definitions=dict(hold='lift to min(R-1, last visible), distances in mm',
                                    hand_rel_blue_change='XY net change from minimum cup distance to hold end',
                                    peak_rel_xy_mm='maximum XY offset change relative to lift',
                                    X_b0_9='b through b+9', X_b1_10='b+1 through b+10'),
                   totals=totals, by_ckpt=by_ckpt, paired=paired(rows), chunks=chunks,
                   rows=rows, demos=demos, boundaries=allb, sensitivity=sens, camera=dict(right=RIGHT, forward=FWD))
    for name, records in [('episodes', rows), ('demos', demos)]:
        write_rows(os.path.join(out, f'p15_{name}.csv'), records)
    with open(os.path.join(out, 'p15_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1, allow_nan=False)
    print('wrote P1.5 results to', out)


if __name__ == '__main__':
    main()
