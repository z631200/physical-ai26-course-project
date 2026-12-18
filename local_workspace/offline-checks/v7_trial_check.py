"""Summarise a V7 recording from its diagnostics JSONL, per attempt and per phase, and compare starts.

usage: python v7_trial_check.py diagnostics/<v7>.jsonl [diagnostics/<other>.jsonl ...]

Per attempt: variant and decel settings, saved or rejected (reasons), length, official condition first
met, phase end reasons, capped phases (new rule and the V7.0 rule), and the Jacobian velocity check.
Per phase (paired table): steps, end reason; horizontal phases: hand past goal, first step past it,
lateral error, velocity before the descent (position difference and Jacobian); descents: crossing of
the previous goal, drift along and across the previous move, xy drift; cups' distance at place start.
V7.1 files carry a post-step log (hand after the command ran). V7.0 files only have the pre-step log;
their table pairs each command with the hand read before the next command (no Jacobian columns).
The other files are matched by attempt number: start positions, light, gripper yaw, episode length,
carry overshoot (same measure, cup_v7_profile.OvershootMonitor).

V7.2 (handoff 2.4.3), for every attempt with a carry:
  * baseline table: last post-step row of the carry projected on d (along) and n = (-d_y, d_x) (lateral),
    hand xy distance, largest hand overshoot, cups' distance at place start, carry steps and end reason
  * command replay: the carry is replayed row by row from the pre-step log (hand read before each command),
    using only what the state machine knew at that step: the goal from the first carry row (pink + grip
    offset), the S-curve plan, the hand guard on the logged hands. The replayed reference must match the
    logged one. LateralFeedback (default settings) then gives the command V7.2 would have sent for the
    same hands. This checks the command logic only: the hand did not respond to these commands (open
    loop), so b settles near Kp |e_lat| instead of the closed-loop value; it says nothing about the gain.
  * V7.2 files (lat_log): the recorded commands are checked against the goal and the step limit.

V7.3 (handoff 2.4.6), for every attempt with a carry:
  * A: the stored command summary (shown max vs first positive step) and a causal float32 replay of the
    command (logged values rounded to float32: an estimate, the log is rounded to 0.01 mm) with the V7.2
    construction and with the V7.3-A construction + correction (StrictCommand)
  * B: the progress limiter replayed on the logged hands (open loop): first step it would change the
    command, first hand crossing, reference distance to the goal and reference speed then, overlap with
    guard holds, steps limited, whether the reference would still reach the goal (stall risk)
  * phases 6-8: per cup largest displacement from the place start, first move > 1 mm, largest single-step
    jump (phase, step in phase) and the hand height / finger width around it (cup_v7_profile.late_metrics)

V7.4 (handoff 2.4.10), causal replay of the along feedback on the logged hands (pre-step log, V7.3-A settings):
first lead over the previous reference, first change of the pull-back, steps until the first guard hold,
pull-back at the first hold / first crossing / end (open loop: the hand did not respond, so the end value is
not a prediction), rate and saturation counts, combined step, exact command check. V7.4 files: the recorded
along summary and the sent-step check.

V7.5-A (handoff 2.4.12), for V7.4 files (along_log): each guard hold window recomputed on its own from the
recorded state (a_entry = the a in use when the window began; hands = the pre-step readings the guard used):
per step x, v, p, w, a_entry, request, adopted value; first step with a positive request, the cap a_entry +
0.2 mm, whether the tracking error e was negative then. Only checks the arithmetic and the timing: the old hand
did not respond to these commands. V7.5-A files: the recorded hold windows.

V7.5-B (handoff 2.4.14): the V7.4 replay again with Ki 0.10 next to Ki 0.20 (files without along feedback only):
first change, pull-back at the first hold / crossing, steps at which a reaches 0.1 / 0.2 / 0.3 mm.

V7.6 (handoff 2.4.17): carry summary per file (max hand past goal, end-10 along median / range, lowest after the
peak, a max, variant), and the hold-rule windows above recomputed on V7.5-B files (Ki 0.10, hold frozen) = the
V7.6 rule on the B hands, before any V7.6 command differs (arithmetic and timing only).

V7.7-A (handoff 2.4.21), for V7.6 files (Ki 0.10 + hold rule): the handoff 2.4.21 base table (holds, first
crossing, peak step, lowest after the peak, nominal arrival / changeover, the last 3 hand speeds the changeover
test used, the same steps' change of a, margins to 400 / 1200), the replay of the V7.6 controller on the logged
hands against the recorded a (consistency), then the same replay with the damping on (open loop: first damped
step, per step e, u, v_h, v_r, D_req, I, D, a vs V7.6 a, steps a grows at +0.05 mm, steps at 1 mm).

V7.7-C: compare hand speed and applied pull-back increments at the original decision.
These are observed samples only. No steps beyond the recorded carry are inferred.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import cup_v7_profile as prof  # noqa: E402

NAMES = ['1 above blue', '2 descend', '3 grasp', '4 lift', '5 carry', '6 place', '7 release', '8 retreat']


def attempts(path):
    return [r for r in (json.loads(l) for l in open(path)) if r.get('type') == 'attempt']


def carry_over(r):
    """Carry overshoot of the hand from sm_log (V5: phase 4, V6: phases 5-6, V7: phase 4)."""
    log = r.get('sm_log')
    sm = r.get('sm')
    p = {'v5': 4, 'v6': 5, 'v7': 4}.get(sm)
    if not log or p is None:
        return None
    idx = [i for i, x in enumerate(log) if x[1] == p]
    if not idx:
        return None
    goal_rows = idx
    if sm == 'v6':    # V6 carries may go past on purpose, then return: measure against the final goal
        nxt = [i for i, x in enumerate(log) if x[1] == 6]
        idx, goal_rows = idx + nxt, nxt or idx
    mon = prof.OvershootMonitor(log[idx[0]][2:5], log[goal_rows[-1]][2:5])
    for i in idx + [idx[-1] + 1]:
        if i < len(log):
            mon.update(log[i][2:5], log[i][5:8])
    return mon.summary()['max_hand_mm']


def segments_of(r):
    """Per-phase metrics: stored (V7.1) or recomputed from the pre-step log (V7.0)."""
    if r.get('segments'):
        return r['segments'], 'post-step log'
    dirs = {m['event']: m['overshoot']['dir'] for m in (r.get('moves') or {}).values()
            if m.get('overshoot', {}).get('dir') is not None}
    rows = prof.pair_pre_log(r.get('sm_log') or [])
    return {str(k): v for k, v in prof.segment_metrics(rows, dirs).items()}, 'pre-step log, paired with the next read'


def baseline(r):
    """Handoff 2.4.3 table row from the post-step log (or the paired pre-step log)."""
    rows = r.get('sm_post_log') or prof.pair_pre_log(r.get('sm_log') or [])
    c = [x for x in rows if x[1] == 4]
    d = ((r.get('moves') or {}).get('carry') or {}).get('overshoot', {}).get('dir')
    if not c or d is None:
        return None
    e = c[-1]
    dx, dy = e[5] - e[2], e[6] - e[3]
    seg = r.get('segments') or segments_of(r)[0]
    reasons = r.get('end_reasons') or []
    return dict(along=1000 * (dx * d[0] + dy * d[1]), lateral=1000 * (-dx * d[1] + dy * d[0]), xy=1000 * math.hypot(dx, dy),
                over=((r.get('moves') or {})['carry']['overshoot'] or {}).get('max_hand_mm'),
                cups=(seg.get('5') or {}).get('cups_xy_at_place_start_mm'), steps=len(c),
                reason=reasons[4] if len(reasons) > 4 else None)


def replay_carry(r, **lat_kw):
    """Replay the carry causally from the pre-step log; returns the check summary or None."""
    log = r.get('sm_log') or []
    idx = [i for i, x in enumerate(log) if x[1] == 4]
    if not idx or idx[0] == 0:
        return None
    v7 = r.get('v7') or {}
    n_acc, n_dec = (v7.get('carry') or {}).get('acc', prof.N_ACC), (v7.get('carry') or {}).get('dec', prof.N_DEC)
    brake = v7.get('brake_steps', prof.BRAKE_STEPS)
    first = log[idx[0]]
    start = list(log[idx[0] - 1][2:5])                       # reference when the carry starts
    off = [first[5] - first[8], first[6] - first[9]]          # grip offset: hand - blue at the first carry step
    goal = [first[11] + off[0], first[12] + off[1], start[2]]
    move = prof.SCurveMove(start, goal, n_acc=n_acc, n_dec=n_dec, brake_steps=brake)
    lat = prof.LateralFeedback(start, goal, True, **lat_kw)
    mon = prof.OvershootMonitor(start, goal)
    ref_err, cmds, bs, steps, refs = 0.0, [], [], [], []
    for i in idx:
        hand, prev = log[i][5:8], log[i - 1][5:8]
        ref = move.step(hand, prev)
        ref_err = max(ref_err, math.dist(ref, log[i][2:5]))
        cmd = lat.step(move, ref, hand)
        refs.append(ref)
        mon.update(cmd, hand)
        cmds.append(cmd)
        bs.append(lat.b)
        steps.append(move.k)
    cst = [math.dist(a, b) for a, b in zip(cmds, cmds[1:])]
    rst = [math.dist(log[a][2:5], log[b][2:5]) for a, b in zip(idx, idx[1:])]
    first_b = next((j for j, b in enumerate(bs) if b != 0), None)
    s = lat.summary()
    return dict(goal_err_mm=1000 * math.dist(goal, log[idx[-1]][2:5]), ref_err_mm=1000 * ref_err,
                dec_start=move.dec_start + 1, first_b_step=None if first_b is None else first_b + 1, planned=move.planned_steps,
                holds=move.holds, b_end=1000 * bs[-1], b_max=1000 * max(abs(b) for b in bs),
                cmd_past_goal=mon.summary()['max_ref_mm'], cmd_step_max=1000 * max(cst),
                cmd_step_excess=1000 * max(c - max(r_, prof.V_PEAK) for c, r_ in zip(cst, rst)),
                along_change=max(abs((c[0] - x[0]) * lat.d[0] + (c[1] - x[1]) * lat.d[1]) for c, x in zip(cmds, refs)) * 1000,
                holds_logged=((r.get('moves') or {}).get('carry') or {}).get('holds'),
                counts={k: s[k] for k in ('active', 'held_frozen', 'limit_clips', 'rate_clips', 'speed_clips')})


def recorded_commands(r):
    """V7.2 files: the commands actually sent, against the goal and the step limit."""
    ll = r.get('lat_log')
    if not ll:
        return None
    c = [x for x in ll if x[1] == 4]
    d = r['moves']['carry']['overshoot']['dir']
    log = [x for x in r['sm_log'] if x[1] == 4]
    goal = log[-1][2:5]
    past = max((x[2] - goal[0]) * d[0] + (x[3] - goal[1]) * d[1] for x in c) * 1000
    st = max(math.dist(a[2:5], b[2:5]) for a, b in zip(c, c[1:])) * 1000
    after = {x[8] for x in ll if x[1] > 4}
    return dict(cmd_past_goal_mm=past, cmd_step_max_mm=st, b_end_mm=c[-1][8], b_after=sorted(after),
                lateral=r.get('lateral'))


def v73_a(r):
    """Stored summary contradiction and the float32 replay of the command check."""
    oc = ((r.get('moves') or {}).get('carry') or {}).get('overshoot_cmd') or {}
    log = r.get('sm_log') or []
    idx = [i for i, x in enumerate(log) if x[1] == 4]
    if not idx or idx[0] == 0:
        return None
    v7 = r.get('v7') or {}
    lat_on = ((v7.get('lateral') or {}).get('enabled'))
    f32 = prof.to_f32
    first = log[idx[0]]
    start = [f32(v) for v in log[idx[0] - 1][2:5]]
    off = [first[5] - first[8], first[6] - first[9]]
    goal = [f32(first[11] + off[0]), f32(first[12] + off[1]), start[2]]
    out = dict(shown=oc.get('max_cmd_mm'), first=oc.get('first_cmd_over'), lat=lat_on)
    for fix in (False, True):
        move = prof.SCurveMove(start, goal, n_dec=(v7.get('carry') or {}).get('dec', prof.N_DEC),
                               brake_steps=v7.get('brake_steps', prof.BRAKE_STEPS))
        lat = prof.LateralFeedback(start, goal, bool(lat_on))
        sc = prof.StrictCommand(goal, prof.OvershootMonitor(start, goal).dir, 'float32', fix=fix)
        nxt = idx + [idx[-1] + 1]
        for i in nxt:
            if i >= len(log):
                break
            hand, prev = log[i][5:8], log[i - 1][5:8]
            if i in idx:
                ref = [f32(v) for v in move.step(hand, prev)]
                lat.step(move, ref, hand)
            else:
                lat.freeze()
            _, info = sc.make(ref, lat.offset())
            sc.check_sent(log[i][0], log[i][1], [f32(v) for v in info['final']], info, True)
        sm_ = sc.summary()
        out['fix' if fix else 'v72'] = dict(past=sm_['n_fails'], max_m=sm_['max_cmd_m'], fixed=sm_['fixed_steps'],
                                            fix_max_m=sm_['fix_max_m'], steps=sm_['steps'])
    return out


def v73_b(r, lookahead=12):
    """Open-loop replay of the progress limiter on the logged hands (pre-step log)."""
    log = r.get('sm_log') or []
    idx = [i for i, x in enumerate(log) if x[1] == 4]
    if not idx or idx[0] == 0:
        return None
    v7 = r.get('v7') or {}
    first = log[idx[0]]
    start = list(log[idx[0] - 1][2:5])
    off = [first[5] - first[8], first[6] - first[9]]
    goal = [first[11] + off[0], first[12] + off[1], start[2]]
    dec = (v7.get('carry') or {}).get('dec', prof.N_DEC)
    lim = prof.ProgressLimiter(start, goal, lookahead)
    move = prof.SCurveMove(start, goal, n_dec=dec, brake_steps=v7.get('brake_steps', prof.BRAKE_STEPS), limiter=lim)
    ref_move = prof.SCurveMove(start, goal, n_dec=dec, brake_steps=v7.get('brake_steps', prof.BRAKE_STEPS))
    d = lim.d
    cross = trig_info = None
    holds_at, m_targets, q_min = [], [], None
    for k, i in enumerate(idx, start=1):
        hand, prev = log[i][5:8], log[i - 1][5:8]
        r0 = ref_move.ref()
        ref_move.step(hand, prev)
        if ref_move.last_held:
            holds_at.append(k)
        before = lim.first_trigger
        move.step(hand, prev)
        if not move.last_held and lim.last and lim.last[2] is not None and lim.last[2] > 0 and lim.last[1] > 0:
            m_targets.append(lim.last[3])
            q = lim.last[0] / lim.last[2]
            q_min = q if q_min is None else min(q_min, q)
        if before is None and lim.first_trigger is not None:
            rr = ref_move.ref()
            trig_info = dict(step=k, ref_left_mm=1000 * ((goal[0] - r0[0]) * d[0] + (goal[1] - r0[1]) * d[1]),
                             ref_speed_mm=1000 * math.dist(rr[:2], r0[:2]), hand_ahead_mm=1000 * lim.last[1],
                             hand_v_mm=1000 * lim.last[2], remaining_mm=1000 * lim.last[0])
        e = (hand[0] - goal[0]) * d[0] + (hand[1] - goal[1]) * d[1]
        if e > 0 and cross is None:
            cross = k
    left = 1000 * (1 - move.frac) * move.length0
    post = r.get('sm_post_log') or prof.pair_pre_log(log)
    c = [x for x in post if x[1] == 4]
    al = [1000 * ((x[5] - goal[0]) * d[0] + (x[6] - goal[1]) * d[1]) for x in c]
    kmax = max(range(len(al)), key=lambda j: al[j]) if al else None
    tail = sorted(al[-10:])[len(al[-10:]) // 2] if al else None
    return dict(trigger=trig_info, cross=cross, holds_near=[h for h in holds_at if trig_info and abs(h - trig_info['step']) <= 15],
                limited=lim.count['limited'], deficit=lim.deficit, min_m=lim.min_m, done=move.done, ref_left_mm=left,
                ran=len(m_targets), min_mt=min(m_targets) if m_targets else None, q_min=q_min,
                max_over=None if kmax is None else (al[kmax], kmax + 1, len(al)), tail_median=tail,
                orig_done_step=next((k for k, i in enumerate(idx, 1) if math.dist(log[i][2:4], goal[:2]) < 2e-5), None),
                steps=len(idx))


def v74_replay(r, ki=prof.AlongFeedback.KI, hold_retreat=False, damp=False, trace=False):
    log = r.get('sm_log') or []
    idx = [i for i, x in enumerate(log) if x[1] == 4]
    if not idx or idx[0] == 0:
        return None
    v7 = r.get('v7') or {}
    f32 = prof.to_f32
    first = log[idx[0]]
    start = [f32(v) for v in log[idx[0] - 1][2:5]]
    off = [first[5] - first[8], first[6] - first[9]]
    goal = [f32(first[11] + off[0]), f32(first[12] + off[1]), start[2]]
    move = prof.SCurveMove(start, goal, n_dec=(v7.get('carry') or {}).get('dec', 150), brake_steps=v7.get('brake_steps', prof.BRAKE_STEPS))
    lat = prof.LateralFeedback(start, goal, True)
    al = prof.AlongFeedback(lat, True, ki=ki, hold_retreat=hold_retreat, damp=damp)
    sc = prof.StrictCommand(goal, lat.d, 'float32', fix=True)
    d = lat.d
    lead = hold = cross = None
    a_at = {}
    reach = {}
    rows = []
    steps = []
    for k, i in enumerate(idx, 1):
        hand, prev = log[i][5:8], log[i - 1][5:8]
        r_prev = move.ref()
        ref = [f32(v) for v in move.step(hand, prev)]
        e = (hand[0] - r_prev[0]) * d[0] + (hand[1] - r_prev[1]) * d[1]
        if lead is None and k > 1 and e > 0 and move.s > move.dec_start:
            lead = k - 1                     # the hand read at step k is the state after step k-1
        if hold is None and move.last_held:
            hold = k
            a_at['hold'] = al.a
        lat.step(move, ref, hand)
        cmd = al.step(move, r_prev, ref, hand, prev)
        if trace:
            rows.append(dict(k=k, total=log[i][0], e=al.last[0], a=al.a, I=al.I, D=al.D, fl=list(al.last[4]), ld=al.last_damp,
                             held=move.last_held))
        _, info = sc.make(ref, lat.offset())
        sc.check_sent(log[i][0], 4, [f32(v) for v in info['final']], info, True)
        steps.append(cmd)
        for th in (0.0001, 0.0002, 0.0003):
            if th not in reach and al.a >= th - 1e-12:
                reach[th] = k
        eg = (hand[0] - goal[0]) * d[0] + (hand[1] - goal[1]) * d[1]
        if cross is None and k > 1 and eg > 0:
            cross = k - 1
            a_at['cross'] = al.a
    upd = al.first_update
    s_ = al.summary()
    return dict(lead=lead, first_update=upd, hold=hold, cross=cross, updatable=None if upd is None or hold is None else max(0, hold - upd),
                a_hold=a_at.get('hold'), a_cross=a_at.get('cross'), a_end=al.a, s=s_, cmd=sc.summary(), reach=reach, rows=rows,
                step_max=max(math.dist(x, y) for x, y in zip(steps, steps[1:])) if len(steps) > 1 else None)


def v75_windows(r):
    al = r.get('along_log') or []
    log = {x[0]: x for x in (r.get('sm_log') or [])}
    d = ((r.get('moves') or {}).get('carry') or {}).get('overshoot', {}).get('dir')
    carry = [x for x in (r.get('sm_log') or []) if x[1] == 4]
    if not al or not d or not carry:
        return []
    g = carry[-1][2:4]
    rate, budget, amax = prof.AlongFeedback.RATE, 4 * prof.AlongFeedback.RATE, prof.AlongFeedback.A_MAX
    out, k = [], 0
    while k < len(al):
        if 'held' not in al[k][6]:
            k += 1
            continue
        j = k
        while j < len(al) and 'held' in al[j][6]:
            j += 1
        a_entry = (al[k - 1][5] if k > 0 else 0.0) / 1000
        a, rows, first_req = a_entry, [], None
        for i in range(k, j):
            t = al[i][0]
            h, hp = log[t][5:7], log[t - 1][5:7]
            x = (h[0] - g[0]) * d[0] + (h[1] - g[1]) * d[1]
            v = (h[0] - hp[0]) * d[0] + (h[1] - hp[1]) * d[1]
            pp = max(0.0, x + 4 * v)
            w = al[i][3] or 0.0
            req = a
            if v > 0 and w > 0:
                a_goal = min(amax, a_entry + min(budget, w * pp))
                req = a + min(max(a_goal - a, 0.0), rate)
            if req > a and first_req is None:
                first_req = (i + 1, al[i][2])
            rows.append((i + 1, x, v, pp, w, req))
            a = req
        out.append(dict(start=k + 1, end=j, steps=j - k, a_entry=a_entry, a_end=a, cap=min(amax, a_entry + budget),
                        first=rows[0], first_req=first_req, v74_a=al[j - 1][5] / 1000))
        k = j
    return out


def carry_planned(r):
    """Planned steps of the carry (holds excluded): from moves.carry.move_steps when it settled, else rebuilt
    from the sm_log start / goal (a capped carry records no move_steps)."""
    carry = (r.get('moves') or {}).get('carry') or {}
    AL4 = [x for x in r.get('along_log') or [] if x[1] == 4]
    if carry.get('move_steps'):
        return carry['move_steps'] - sum(1 for x in AL4 if 'held' in x[6])
    lg = r['sm_log']
    i0 = next(j for j, x in enumerate(lg) if x[1] == 4)
    st = lg[i0 - 1][2:5]
    off = [lg[i0][5] - lg[i0][8], lg[i0][6] - lg[i0][9]]
    v7 = r.get('v7') or {}
    return prof.SCurveMove(st, [lg[i0][11] + off[0], lg[i0][12] + off[1], st[2]], n_dec=(v7.get('carry') or {}).get('dec', 150),
                           brake_steps=v7.get('brake_steps', prof.BRAKE_STEPS)).planned_steps


def v77_log_replay(r, damp=True, aw=False, tail=False, tail_steps=12, tail_ki=0.03, ki=0.10, rate=prof.AlongFeedback.RATE, a_max=prof.AlongFeedback.A_MAX,
                   kv=prof.AlongFeedback.KV, dlim=prof.AlongFeedback.D_LIM, budget=4 * prof.AlongFeedback.RATE):
    """The V7.6 / V7.7-A along rule driven by the recorded along_log of a V7.6 file (e, w, hold flags, hold x/v/p),
    not by the 0.01 mm-rounded sm_log positions. Path / step bounds are left out (none bound in the V7.6 runs:
    speed_clips = bound_clips = 0); open loop: the hands did not respond to the damped a."""
    out, a, I, D, req_clip = [], 0.0, 0.0, 0.0, False
    carry = (r.get('moves') or {}).get('carry') or {}
    AL4 = [x for x in r['along_log'] if x[1] == 4]
    planned = carry_planned(r) if (tail or carry.get('move_steps')) else 0
    nh = 0
    e_prev, was_held, released, a_entry = None, False, False, None
    for k, row in enumerate(r['along_log'], 1):
        e = None if row[2] is None else row[2] / 1000
        w = row[3] or 0.0
        held = 'held' in row[6]
        u = None if (e is None or e_prev is None) else e - e_prev
        D_req = None
        if not held:
            nh += 1                                        # k after this step (holds do not advance it)
        R = max(0, planned - nh)
        if not held and was_held:
            was_held = False
            if damp or aw or tail:
                released = True
            if damp:
                I, D = a, 0.0
        if e is None:
            pass
        elif held:
            if not was_held:
                a_entry = a
            was_held = True
            x, v, pp = row[7], row[8], row[9]
            if v is not None and v > 0 and w > 0:
                a_goal = min(a_max, a_entry + min(budget, w * pp / 1000))
                a += min(max(a_goal - a, 0.0), rate)
        elif w > 0:
            e_i = max(0.0, e + 4 * u) if (aw and released and e > 0 and u is not None and u < 0) else e
            ki_eff = tail_ki if (tail and released and R <= tail_steps) else ki
            dI = max(min(ki_eff * w * e_i, rate), -rate)
            req_clip = ki_eff * w * e_i > rate
            if damp and released:
                D_req = 0.0 if u is None else max(min(kv * w * u, dlim), -dlim)
                L, U = max(0.0, a - rate), min(a_max, a + rate)
                D = min(max(D_req, max(-dlim, L - I)), min(dlim, U - I))
                I = min(max(I + dI, max(0.0, L - D)), min(a_max, U - D))
                a = I + D
            else:
                a = min(max(a + dI, 0.0), a_max)
        e_prev = e
        out.append(dict(k=k, total=row[0], e=e, u=u, D_req=D_req, I=I, D=D, a=a, released=released, R=R, held=held,
                        req_clip=(not held and w > 0 and e is not None and req_clip)))
    return out


def changeover_window(r):
    """Last three carry decisions (mm/step), joined by total step, or None if incomplete."""
    carry = (r.get('moves') or {}).get('carry') or {}
    n = carry.get('settle_step')
    d = (carry.get('overshoot') or {}).get('dir')
    post = {row[0]: row for row in r.get('sm_post_log') or [] if row[1] == 4}
    along = {row[0]: row for row in r.get('along_log') or [] if row[1] == 4}
    if not n or n < 3 or not d or len(post) != n or max(post) - min(post) + 1 != n:
        return None
    cfg = (r.get('v7') or {}).get('along') or {}
    # With hold logging the four hold fields precede the six damping fields.
    vh_index = 8 + (4 if cfg.get('hold_retreat') else 0)
    speeds, changes, sources = [], [], []
    for k in range(max(post) - 2, max(post) + 1):
        row, prev = along.get(k), along.get(k - 1)
        if row is None or prev is None or row[5] is None or prev[5] is None:
            return None
        vh = row[vh_index] if cfg.get('damp') and len(row) > vh_index else None
        if vh is None:
            # Command k sees the results of k-1 and k-2, never post[k].
            if k - 1 not in post or k - 2 not in post:
                return None
            vh = 1000 * sum((post[k - 1][5 + i] - post[k - 2][5 + i]) * d[i] for i in range(2))
            sources.append('post diff')
        else:
            sources.append('along_log')
        speeds.append(vh)
        changes.append(row[5] - prev[5])  # a[k] is already applied to the planned command.
    return speeds, changes, sources


def settle_replay(r, vh_lim=0.020, da_lim=0.010):
    """B / C1 / C2 counters (handoff 2.4.26) over the recorded carry, from the nominal arrival to the recorded
    changeover. Hands from sm_log (pre-command, 0.01 mm), v_h from along_log column 12 when logged (damped files),
    else the sm_log difference; da from along_log column 5. Returns None if the carry did not settle."""
    carry = (r.get('moves') or {}).get('carry') or {}
    n, arr, d = carry.get('settle_step'), carry.get('move_steps'), (carry.get('overshoot') or {}).get('dir')
    lg = [x for x in r.get('sm_log') or [] if x[1] == 4]
    AL = [x for x in r.get('along_log') or [] if x[1] == 4]
    if not n or not arr or not d or len(lg) != n or len(AL) != n:
        return None
    allg = {x[0]: x for x in r['sm_log']}
    cfg = (r.get('v7') or {}).get('along') or {}
    vi = 8 + (4 if cfg.get('hold_retreat') else 0)
    cnt = dict(b=0, c1=0, c2=0)
    first = dict(b=None, c1=None, c2=None)
    rows, devs = [], []
    for j in range(arr - 1, n):
        row, a_row = lg[j], AL[j]
        prev = allg.get(row[0] - 1)
        h, hp = row[5:8], prev[5:8] if prev else None
        moved = None if hp is None else 1000 * math.dist(h, hp)
        xy = 1000 * math.dist(h[:2], lg[-1][2:4])            # the reference stands on the goal after arrival
        vh_log = a_row[vi] if cfg.get('damp') and len(a_row) > vi else None
        vh_diff = None if hp is None else 1000 * ((h[0] - hp[0]) * d[0] + (h[1] - hp[1]) * d[1])
        if vh_log is not None and vh_diff is not None:
            devs.append(abs(vh_log - vh_diff))
        vh = vh_log if vh_log is not None else vh_diff
        da = a_row[5] - AL[j - 1][5] if j > 0 else None
        held = 'held' in a_row[6]
        base = xy < 3.0 and moved is not None and moved < 0.3
        c1 = base and vh is not None and abs(vh) <= vh_lim + 1e-12 and not held
        c2 = c1 and da is not None and abs(da) <= da_lim + 1e-12
        for k_, v in (('b', base), ('c1', c1), ('c2', c2)):
            cnt[k_] = cnt[k_] + 1 if v else 0
            if cnt[k_] >= 3 and first[k_] is None:
                first[k_] = j + 1
        rows.append((j + 1, vh, da, dict(cnt)))
    return dict(arrival=arr, settle=n, first=first, rows=rows, vh_dev=max(devs) if devs else None)


def carry_summary(r):
    d = ((r.get('moves') or {}).get('carry') or {}).get('overshoot', {}).get('dir')
    c = [x for x in (r.get('sm_post_log') or []) if x[1] == 4]
    if not d or not c:
        return None
    g = c[-1][2:4]
    al = [1000 * ((x[5] - g[0]) * d[0] + (x[6] - g[1]) * d[1]) for x in c]
    t = sorted(al[-10:])
    k = max(range(len(al)), key=lambda j: al[j])
    return dict(mx=r['moves']['carry']['overshoot'].get('max_hand_mm'), med=(t[4] + t[5]) / 2, rng=t[-1] - t[0], low=min(al[k:]),
                vend=al[-1] - al[-2], amax=(r.get('along') or {}).get('max_a_mm'))


def f(v, nd=2):
    return '—' if v is None else f'{v:.{nd}f}'


def main():
    main_path, others = sys.argv[1], sys.argv[2:]
    rs = attempts(main_path)
    print(f'{os.path.basename(main_path)}: {len(rs)} attempts, saved {sum(bool(r.get("saved_this")) for r in rs)}')
    for r in rs:
        v7 = r.get('v7') or {}
        print(f'\nattempt {r["attempt"]}: {v7.get("variant", "V7.0 (no config stored)")} '
              f'{"decel p1 %s / carry %s" % (v7["above_blue"]["dec"], v7["carry"]["dec"]) if v7 else ""}, '
              f'saved {r.get("saved_this")}, label {r.get("label")}, steps {r.get("steps")}, '
              f'official condition first met at {r.get("first_aligned_step")}')
        print(f'   end reasons {r.get("end_reasons")}, capped {r.get("capped")}, V7.0 cap rule {r.get("capped_v70")}, '
              f'light {r.get("light")}, yaw offset {r.get("yaw_offset")}')
        for reason in r.get('reject_reasons') or []:
            print('   reject:', reason)
        if r.get('jac_check'):
            print(f'   Jacobian vs position difference (mm/step): {r["jac_check"]}')
        for kind, m in (r.get('moves') or {}).items():
            o = m.get('overshoot', {})
            print(f'   {kind}: {m.get("length_mm")} mm, accel/decel {m.get("acc", 30)}/{m.get("dec", 45)}, planned '
                  f'{m.get("planned_steps")}, moved {m.get("move_steps")} (+{m.get("holds")} held), settled at '
                  f'{m.get("settle_step")} | original window: ref {o.get("max_ref_mm")} mm, hand {o.get("max_hand_mm")} mm')
        seg, src = segments_of(r)
        reasons = r.get('end_reasons') or [None] * 8
        print(f'   per phase ({src}; mm and mm/step)')
        print('   phase          steps  end            past goal  @step  first>0  lateral  end v (diff / jac)  '
              'cross prev  drift along  drift lat  xy drift')
        for k in sorted(seg, key=int):
            s = seg[k]
            i = int(k)
            ev = f'{f(s.get("end_v_along"), 3)} / {f(s.get("end_vjac_along"), 3)}' if 'end_v_along' in s else ''
            print(f'   {NAMES[i]:<14} {s["steps"]:5d}  {str(reasons[i] if i < len(reasons) else ""):<14} '
                  f'{f(s.get("over_max_mm")):>9}  {str(s.get("over_step", "")):>5}  {str(s.get("first_over_step", "") or ""):>7}  '
                  f'{f(s.get("lat_max_mm")):>7}  {ev:>18}  {f(s.get("cross_prev_goal_max_mm")):>10}  '
                  f'{f(s.get("drift_along_max_mm")):>11}  {f(s.get("drift_lat_max_mm")):>9}  {f(s.get("xy_drift_max_mm")):>8}')
        if '5' in seg and 'cups_xy_at_place_start_mm' in seg['5']:
            print(f'   cups xy distance when the place starts: {seg["5"]["cups_xy_at_place_start_mm"]:.2f} mm')
        end = r.get('end', {})
        b, p = end.get('blue_cup') or end.get('blue'), end.get('pink_cup') or end.get('pink')
        if b and p:
            print(f'   final blue - pink: dx {1000 * (b[0] - p[0]):.1f} mm, dy {1000 * (b[1] - p[1]):.1f} mm, dz {1000 * (b[2] - p[2]):.1f} mm')
    print('\nV7.2 baseline (handoff 2.4.3; last carry row, mm)')
    print('   attempt  along   lateral  hand xy  max hand over  cups at place  carry steps  end')
    for r in rs:
        b = baseline(r)
        if b:
            print(f'   {r["attempt"]:7d}  {b["along"]:+6.2f}  {b["lateral"]:+7.2f}  {b["xy"]:7.2f}  {f(b["over"], 4):>13}  '
                  f'{f(b["cups"]):>13}  {b["steps"]:11d}  {b["reason"]}')
    print('\nV7.2 command replay from the pre-step log (causal; open loop: the hands are the logged ones)')
    for r in rs:
        c = replay_carry(r)
        if c is None:
            continue
        print(f'   attempt {r["attempt"]}: goal from the first row vs logged end {c["goal_err_mm"]:.4f} mm, replayed reference vs '
              f'log max {c["ref_err_mm"]:.4f} mm, {c["holds"]} holds (logged {c["holds_logged"]}; the log is rounded to 0.01 mm); decel starts at plan step {c["dec_start"]} of '
              f'{c["planned"]}, first b at carry step {c["first_b_step"]}')
        print(f'      b end {c["b_end"]:+.3f} mm (max |b| {c["b_max"]:.3f}), command past goal {c["cmd_past_goal"]} mm, '
              f'command change along {c["along_change"]:.0e} mm, max command step {c["cmd_step_max"]:.3f} mm '
              f'(above max(ref step, 1.8) by {c["cmd_step_excess"]:+.3f}), counters {c["counts"]}')
        rc = recorded_commands(r)
        if rc:
            print(f'      recorded V7.2 commands: past goal {rc["cmd_past_goal_mm"]:.4f} mm, max step {rc["cmd_step_max_mm"]:.3f} mm, '
                  f'b end {rc["b_end_mm"]} mm, b after the carry {rc["b_after"]}, summary {rc["lateral"]}')
    print('\nV7.3-A command check (stored summary; float32 replay = estimate from the rounded log)')
    for r in rs:
        a = v73_a(r)
        if a is None:
            continue
        contra = a['shown'] == 0.0 and a['first'] is not None
        print(f'   attempt {r["attempt"]}: stored max {a["shown"]} mm, first positive at {a["first"]} -> '
              f'{"CONTRADICTION (shown 0 but positive)" if contra else "consistent"}; lateral {a["lat"]}')
        for k, name in (('v72', 'V7.2 construction'), ('fix', 'V7.3-A construction')):
            x = a[k]
            print(f'      {name}: {x["steps"]} window steps, past goal {x["past"]} (max {x["max_m"]:.3e} m), '
                  f'corrected {x["fixed"]} steps (max {x["fix_max_m"]:.2e} m)')
    print('\nV7.3-B progress limiter, open-loop replay on the logged hands (look-ahead 12)')
    for r in rs:
        b = v73_b(r)
        if b is None:
            continue
        t = b['trigger']
        tr = 'never' if t is None else (f'carry step {t["step"]} (ref {t["ref_left_mm"]:.2f} mm from the goal, ref speed '
                                         f'{t["ref_speed_mm"]:.3f} mm/step, hand ahead {t["hand_ahead_mm"]:.3f}, v '
                                         f'{t["hand_v_mm"]:.3f}, remaining {t["remaining_mm"]:.2f} mm)')
        print(f'   attempt {r["attempt"]}: first change {tr}; first hand crossing step {b["cross"]}; guard holds within 15 steps '
              f'{b["holds_near"]}; limited {b["limited"]} steps, deficit {b["deficit"]:.1f}, min m {b["min_m"]:.3f}; '
              f'reference reaches the goal {b["done"]} (left {b["ref_left_mm"]:.3f} mm after {b["steps"]} logged steps; '
              f'original reached it at step {b["orig_done_step"]}; the log ends when the original phase ended, so a later '
              f'arrival cannot show here)')
        mo = b['max_over']
        print(f'      limiter ran {b["ran"]} steps, min m_target {f(b["min_mt"], 3)}, min remaining / v {f(b["q_min"], 2)} steps '
              f'(guard bound: > {prof.BRAKE_STEPS}, m >= {prof.smoothstep(prof.BRAKE_STEPS / 12):.3f}); hand max past goal '
              f'{mo[0]:.3f} mm at carry step {mo[1]} of {mo[2]}, median of the last 10 steps {b["tail_median"]:+.3f} mm '
              f'({"steady lead: B cannot remove it" if b["tail_median"] > 0 else "transient: the case B targets"})')
    print('\nV7.4 along feedback, causal replay on the logged hands (open loop; V7.3-A settings + Ki 0.2, 0.05 mm/step, 1 mm)')
    for r in rs:
        v = v74_replay(r)
        if v is None:
            continue
        mm_ = lambda x: '—' if x is None else f'{x * 1000:.3f}'
        c = v['cmd']
        print(f'   attempt {r["attempt"]}: hand first ahead of the previous reference (decel) after step {v["lead"]}, first change at '
              f'step {v["first_update"]}, first guard hold at step {v["hold"]} ({v["updatable"]} steps to update before it), first '
              f'crossing after step {v["cross"]}; pull-back at the first hold {mm_(v["a_hold"])} mm, at the crossing '
              f'{mm_(v["a_cross"])} mm, at the end {mm_(v["a_end"])} mm (open loop)')
        s_ = v['s']
        print(f'      active {s_["active"]}, held {s_["held_frozen"]}, rate {s_["rate_clips"]}, at 1 mm {s_["sat_max"]}, at 0 {s_["sat_zero"]}, '
              f'speed {s_["speed_clips"]}, bound {s_["bound_clips"]}, infeasible {s_["infeasible"]}, reversals {s_["reversals"]}, '
              f'max backstep {s_["max_backstep_mm"]} mm, max command step {v["step_max"] * 1000:.3f} mm; exact check: sent past goal '
              f'{c["n_fails"]} (max {c["max_cmd_m"]:.2e} m), corrected {c["fixed_steps"]}')
        if r.get('along'):
            print(f'      recorded V7.4: {r["along"]}')
    print('\nV7.5-B (Ki 0.10, hold freeze kept) vs V7.4 (Ki 0.20), same causal open-loop replay on the logged hands')
    for r in rs:
        if r.get('along_log'):
            continue                          # only files without along feedback (the hand did not respond to a)
        out = {ki: v74_replay(r, ki) for ki in (0.20, 0.10)}
        if out[0.20] is None:
            continue
        mm_ = lambda x: '—' if x is None else f'{x * 1000:.3f}'
        for ki, v in out.items():
            s_ = v['s']
            rc = v['reach']
            print(f'   attempt {r["attempt"]} Ki {ki:.2f}: first change at step {v["first_update"]}, first hold at step {v["hold"]}; a at the '
                  f'first hold {mm_(v["a_hold"])} mm, at the first crossing {mm_(v["a_cross"])} mm; a reaches 0.1/0.2/0.3 mm at step '
                  f'{rc.get(0.0001)}/{rc.get(0.0002)}/{rc.get(0.0003)}; rate clips {s_["rate_clips"]}, at 1 mm {s_["sat_max"]}, '
                  f'reversals {s_["reversals"]}, past goal {v["cmd"]["n_fails"]}, max step {v["step_max"] * 1000:.3f} mm')
    print('\ncarry summary (handoff 2.4.17 table): max hand past goal, end-10 along median / range, lowest after the peak, last step, a max (mm)')
    for r in rs + [x for path in others for x in attempts(path)]:
        c = carry_summary(r)
        if c:
            print(f'   {(r.get("v7") or {}).get("variant", "?"):7s} attempt {r["attempt"]}: max {c["mx"]}, median {c["med"]:+.4f}, range {c["rng"]:.3f}, '
                  f'lowest after peak {c["low"]:+.3f}, last post-step {c["vend"]:+.3f}, a max {c["amax"]}')
            window = changeover_window(r)
            if window:
                speeds, changes, sources = window
                print(f'      decision window (mm/step): v_h {[round(v, 6) for v in speeds]} '
                      f'({", ".join(sources)}), same-step da {[round(v, 6) for v in changes]}')
            elif r.get('along_log'):
                print('      decision window unavailable (not settled or incomplete)')
    print('\nV7.7-C (handoff 2.4.26): B / C1 / C2 changeover replayed on the recorded carry, nominal arrival -> recorded changeover '
          '(C1 |v_h| <= 0.020, C2 also |da| <= 0.010 mm/step, 3 in a row; "not in data" = would still wait at the recorded end)')
    for r in rs + [x for path in others for x in attempts(path)]:
        v = settle_replay(r)
        if v is None:
            continue
        last = v['rows'][-3:]
        fmt = lambda f_: 'not in data' if f_ is None else f_
        print(f'   {(r.get("v7") or {}).get("variant", "?"):7s} attempt {r["attempt"]}: arrival {v["arrival"]}, recorded changeover {v["settle"]}; '
              f'first B {fmt(v["first"]["b"])}, C1 {fmt(v["first"]["c1"])}, C2 {fmt(v["first"]["c2"])}; last 3 v_h '
              f'{[round(x[1], 6) for x in last]}, da {[round(x[2], 6) for x in last]}'
              + ('' if v['vh_dev'] is None else f'; along_log v_h vs sm_log difference max {v["vh_dev"]:.4f} mm'))
    print('\nV7.8 (handoff 2.4.29): tail gain 0.03 for R <= 12, on V7.7-B / V7.7-C2 files (along_log replay; open loop, '
          'hands fixed: checks the arithmetic, the R count and the first tail step, not the convergence)')
    for r in rs + [x for path in others for x in attempts(path)]:
        cfg = (r.get('v7') or {}).get('along') or {}
        if not (r.get('along_log') and cfg.get('damp') and cfg.get('anti_windup') and not cfg.get('tail')):
            continue
        base = v77_log_replay(r, damp=True, aw=True)
        rec = [x[5] for x in r['along_log'] if x[1] == 4]
        dev = max(abs(x['a'] * 1000 - y) for x, y in zip(base, rec))
        new = v77_log_replay(r, damp=True, aw=True, tail=True)
        AL4 = [x for x in r['along_log'] if x[1] == 4]
        carry = r['moves']['carry']
        arr = carry.get('move_steps') or (carry_planned(r) + sum(1 for x in AL4 if 'held' in x[6]))
        r12 = next((x for x in new if x['R'] <= 12 and not x['held']), None)   # R is counted in the tail replay
        if r12:
            r12 = dict(r12, I=base[r12['k'] - 1]['I'])
        ft = next((x for x, y in zip(base, new) if abs(x['a'] - y['a']) > 1e-12), None)
        ia = base[arr - 1] if arr and arr <= len(base) else None
        def amp(rows, k0, k1):
            seg = [x['a'] for x in rows if k0 <= x['k'] <= k1]
            return (max(seg) - min(seg)) * 1000 if seg else None
        n = len(base)
        print(f'   {(r.get("v7") or {}).get("variant", "?"):8s} attempt {r["attempt"]}: replay vs recorded a {dev:.1e} mm; R 12 at carry step '
              f'{r12["k"] if r12 else None} (I {r12["I"] * 1000:.4f} mm); nominal arrival {arr} (I {ia["I"] * 1000:.4f} mm); first a change with the '
              f'tail gain at step {ft["k"] if ft else None}; I at the arrival {ia["I"] * 1000:.4f} -> '
              f'{new[arr - 1]["I"] * 1000:.4f} mm; a range from the arrival to step {n}: {amp(base, arr, n):.3f} -> {amp(new, arr, n):.3f} mm')
    print('\nV7.7-A base table (handoff 2.4.21; V7.6 files) and open-loop replay of the damping on the logged hands')
    for r in rs:
        cfg = (r.get('v7') or {}).get('along') or {}
        if not (r.get('along_log') and cfg.get('hold_retreat') and abs(cfg.get('ki', 0) - 0.10) < 1e-9) or cfg.get('damp'):
            continue                          # V7.6 files only (V7.7-A files: see the V7.7-B section)
        d = r['moves']['carry']['overshoot']['dir']
        post = [x for x in r['sm_post_log'] if x[1] == 4]
        g = post[-1][2:4]
        along = [1000 * ((x[5] - g[0]) * d[0] + (x[6] - g[1]) * d[1]) for x in post]
        AL = r['along_log']
        holds, k = [], 0
        while k < len(AL):
            if 'held' in AL[k][6]:
                j = k
                while j < len(AL) and 'held' in AL[j][6]:
                    j += 1
                holds.append(f'{k + 1}-{j}')
                k = j
            else:
                k += 1
        first = next((j + 1 for j, v in enumerate(along) if v > 0), None)
        pk = max(range(len(along)), key=lambda j: along[j])
        t = sorted(along[-10:])
        lg = r['sm_log']
        i0 = next(j for j, x in enumerate(lg) if x[1] == 4)
        st = lg[i0 - 1][2:5]
        off = [lg[i0][5] - lg[i0][8], lg[i0][6] - lg[i0][9]]
        mv = prof.SCurveMove(st, [lg[i0][11] + off[0], lg[i0][12] + off[1], st[2]], n_dec=150, brake_steps=4)
        arr = mv.planned_steps + sum(1 for x in AL if 'held' in x[6])     # holds freeze the progress
        n = len(post)
        window = changeover_window(r)
        vh = [round(v, 3) for v in window[0]] if window else 'N/A'
        da = [round(v, 3) for v in window[1]] if window else 'N/A'
        tot = next(x[0] for x in r['sm_log'] if x[1] == 4) + n
        print(f'   attempt {r["attempt"]}: holds {", ".join(holds)}; first crossing / peak step {first} / {pk + 1}; peak {r["moves"]["carry"]["overshoot"]["max_hand_mm"]}; '
              f'lowest after peak {min(along[pk:]):+.3f}; end-10 median / range {(t[4] + t[5]) / 2:+.3f} / {t[-1] - t[0]:.3f}; nominal arrival / '
              f'changeover {arr} / {n}; last 3 hand speeds {vh}, same steps da {da}; margin {400 - n} / {1200 - r["steps"]}')
        v0 = v77_log_replay(r, damp=False)
        rec = [x[5] for x in AL]
        dev = max(abs(x['a'] * 1000 - y) for x, y in zip(v0, rec))
        print(f'      V7.6 rule replayed from along_log (e, w, flags, hold x/v/p; 1e-6 mm) vs recorded a: max difference {dev:.2e} mm '
              f'over {len(rec)} steps (sm_log positions are rounded to 0.01 mm, so the hands are not used)')
        v1 = v77_log_replay(r, damp=True)
        fd = next((x for x in v1 if x['D_req'] is not None), None)
        if fd is None:
            print('      damping: no hold ended in the carry -> not active (same as V7.6)')
            continue
        k0 = fd['k']
        def runs(rs_):
            best = cur = 0
            for x, y in zip(rs_, rs_[1:]):
                cur = cur + 1 if y['a'] - x['a'] >= 0.00005 - 1e-12 else 0
                best = max(best, cur)
            return best
        aft0, aft1 = [x for x in v0 if x['k'] >= k0], [x for x in v1 if x['k'] >= k0]
        dm = [x for x in v1 if x['D_req'] is not None]
        print(f'      damping (open loop on the V7.6 errors): first damped carry step {k0} (total {fd["total"]}); damped steps {len(dm)}, '
              f'|D| at 0.08 mm {sum(1 for x in dm if abs(x["D"]) >= 0.00008 - 1e-15)}, max |D| {max(abs(x["D"]) for x in dm) * 1000:.3f} mm; '
              f'longest run of +0.05 mm steps V7.6 {runs(aft0)} -> {runs(aft1)}; steps at 1 mm {sum(1 for x in aft0 if x["a"] >= 0.001 - 1e-12)} -> '
              f'{sum(1 for x in aft1 if x["a"] >= 0.001 - 1e-12)}; max a {max(x["a"] for x in aft0) * 1000:.3f} -> {max(x["a"] for x in aft1) * 1000:.3f} mm')
        sl = {x[0]: x for x in r['sm_log']}
        for x0, x1 in zip(v0, v1):
            if k0 <= x1['k'] < k0 + 12:
                t_ = x1['total']
                vr = ((sl[t_][2] - sl[t_ - 1][2]) * d[0] + (sl[t_][3] - sl[t_ - 1][3]) * d[1]) * 1000 if t_ - 1 in sl else float('nan')
                print(f'         {x1["k"]}: e {x1["e"] * 1000:+.3f} u {x1["u"] * 1000:+.3f} (v_r ~{vr:+.3f}, v_h ~{x1["u"] * 1000 + vr:+.3f}) D_req '
                      f'{x1["D_req"] * 1000:+.3f} I {x1["I"] * 1000:.3f} D {x1["D"] * 1000:+.3f} a {x1["a"] * 1000:.3f} (V7.6 {x0["a"] * 1000:.3f})')
    print('\nV7.7-B anti-windup, open loop on the recorded errors of V7.7-A files (along_log; arithmetic and timing only)')
    for r in rs:
        cfg = (r.get('v7') or {}).get('along') or {}
        if not (r.get('along_log') and cfg.get('damp') and not cfg.get('anti_windup')):
            continue
        base = v77_log_replay(r, damp=True, aw=False)
        rec = [x[5] for x in r['along_log']]
        dev = max(abs(x['a'] * 1000 - y) for x, y in zip(base, rec))
        new = v77_log_replay(r, damp=True, aw=True)
        def stat(rows):
            aft = [x for x in rows if x['released']]
            def run(key):
                best = cur = 0
                for x in aft:
                    cur = cur + 1 if key(x) else 0
                    best = max(best, cur)
                return best
            prev = {x['k']: x for x in rows}
            up = run(lambda x: x['k'] - 1 in prev and x['a'] - prev[x['k'] - 1]['a'] >= 0.00005 - 1e-12)
            return dict(req=run(lambda x: x['req_clip']), up=up, i_max=sum(1 for x in aft if x['I'] >= 0.001 - 1e-12),
                        a_max=sum(1 for x in aft if x['a'] >= 0.001 - 1e-12), amax=max((x['a'] for x in aft), default=0) * 1000)
        s0, s1 = stat(base), stat(new)
        first = next((x for x, y in zip(base, new) if abs(x['a'] - y['a']) > 1e-12), None)
        print(f'   attempt {r["attempt"]}: V7.7-A rule replayed vs recorded a: max difference {dev:.2e} mm; first change at carry step '
              f'{first["k"] if first else None}; after the first release V7.7-A -> V7.7-B: longest run of rate-limited positive integral '
              f'requests {s0["req"]} -> {s1["req"]}, of +0.05 mm steps of a {s0["up"]} -> {s1["up"]}, steps with I at 1 mm {s0["i_max"]} -> '
              f'{s1["i_max"]}, a at 1 mm {s0["a_max"]} -> {s1["a_max"]}, max a {s0["amax"]:.3f} -> {s1["amax"]:.3f} mm')
        if first:
            for x0, x1 in zip(base, new):
                if first['k'] <= x1['k'] < first['k'] + 10:
                    ei = max(0.0, x1['e'] + 4 * x1['u']) if (x1['e'] > 0 and x1['u'] < 0) else x1['e']
                    print(f'      {x1["k"]}: e {x1["e"] * 1000:+.3f} u {x1["u"] * 1000:+.3f} e_I {ei * 1000:+.3f}; I {x0["I"] * 1000:.3f} -> '
                          f'{x1["I"] * 1000:.3f}, D {x0["D"] * 1000:+.3f} -> {x1["D"] * 1000:+.3f}, a {x0["a"] * 1000:.3f} -> {x1["a"] * 1000:.3f}')
    print('\nhold rule (V7.5-A / V7.6), each guard hold window recomputed from the recorded state of the main file '
          '(arithmetic and timing only; on a Ki 0.20 hold-frozen file = V7.5-A, on a Ki 0.10 one = V7.6)')
    for r in rs:
        for wdw in v75_windows(r):
            st, x, v, pp, w, req = wdw['first']
            fr = wdw['first_req']
            print(f'   attempt {r["attempt"]}: hold at carry steps {wdw["start"]}-{wdw["end"]} ({wdw["steps"]} steps), a_entry '
                  f'{wdw["a_entry"] * 1000:.3f} mm (the recorded run kept it), first step x {x * 1000:+.3f} v {v * 1000:+.3f} p {pp * 1000:.3f} '
                  f'w {w:.3f} mm; first positive request at step {fr[0] if fr else None} (tracking error e {fr[1] if fr else None} mm); '
                  f'a at the end {wdw["a_end"] * 1000:.3f} mm (cap {wdw["cap"] * 1000:.3f})')
        if r.get('along') and r['along'].get('windows') is not None:
            print(f'   attempt {r["attempt"]} recorded V7.5-A windows: {r["along"]["windows"]}')
    print('\nphases 6-8 (place, release, retreat): cups from the place start (post-step log; phase, step in phase)')
    for r in rs:
        rows = r.get('sm_post_log') or prof.pair_pre_log(r.get('sm_log') or [])
        m = prof.late_metrics(rows, r.get('late_log') or [], ((r.get('lateral') or {}).get('final_b_mm') or 0) / 1000)
        if not m:
            continue
        for cup in ('blue', 'pink'):
            c = m[cup]
            print(f'   attempt {r["attempt"]} {cup:<4}: max {c["max_disp_mm"]:.2f} mm at {c["max_disp_at"]}, first > 1 mm at '
                  f'{c["first_over_1mm_at"]}, largest one-step jump {c["max_step_jump_mm"]:.2f} mm at {c["max_step_jump_at"]}, '
                  f'net per phase {c["net_per_phase_mm"]}')
        j = m['blue']['max_step_jump_at']
        ph = [x for x in rows if x[1] == j[0] - 1]
        if ph and j[1] >= 2:
            x0, x1 = ph[j[1] - 2], ph[j[1] - 1]
            print(f'      around the blue jump: hand z above blue {1000 * (x0[7] - x0[10]):.1f} -> {1000 * (x1[7] - x1[10]):.1f} mm, '
                  f'width {1000 * x0[14]:.1f} -> {1000 * x1[14]:.1f} mm, blue z {1000 * x0[10]:.1f} -> {1000 * x1[10]:.1f} mm, '
                  f'hand xy to blue {1000 * math.hypot(x1[5] - x1[8], x1[6] - x1[9]):.2f} mm')
        print(f'      cups xy at phase ends {m["cups_xy_mm_at_phase_end"]}, width at phase ends {m["width_mm_at_phase_end"]}')
    for path in others:
        os_ = {r['attempt']: r for r in attempts(path)}
        print(f'\ncompare with {os.path.basename(path)} (same attempt number)')
        for r in rs:
            o = os_.get(r['attempt'])
            if o is None:
                continue
            s1, s2 = r.get('start', {}), o.get('start', {})
            same = all(s1.get(k) and s2.get(k) and math.dist(s1[k], s2[k]) < 1e-4 for k in ('blue', 'pink'))
            yaw = (r.get('yaw_offset'), o.get('yaw_offset'))
            light = (r.get('light'), o.get('light'))
            print(f'   attempt {r["attempt"]}: same cup starts {same}, yaw {yaw[0]} vs {yaw[1]}, light {light[0]} vs {light[1]}, '
                  f'steps {r.get("steps")} vs {o.get("steps")}, condition met {r.get("first_aligned_step")} vs '
                  f'{o.get("first_aligned_step")}, carry hand past goal {carry_over(r)} vs {carry_over(o)} mm')


if __name__ == '__main__':
    main()
