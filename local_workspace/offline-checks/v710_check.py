"""V7.10 offline check (handoff 2.4.37): phase 1 (empty approach above the blue cup) decel 45 -> 90 steps.

No control code changes: --v7-p1-dec already exists. This script
  A. reproduces the 2.4.37 phase 1 table from V7.8-C2 (and V7.9-B) records, checks phases 1-4 identical between them
  B. nominal phase 1 steps for 45 / 90 decel from the recorded lengths (2.4.37: 244/228/259 -> 266/251/282)
  C. SCurveMove with n_dec 90: long and short moves, decel steps used, monotone progress, zero end speed, step
     <= v_peak, moving goal still ends on it, guard hold does not advance and releases, vertical move has no
     horizontal direction (OvershootMonitor drift fallback)
  D. state machine on the stub env (float32/64 x 2 directions): V7.8-C2 vs V7.8-C2 + p1_dec 90: config differs only
     in above_blue.dec (+ variant custom), phase 1 planned steps, no command / step / infeasible / cap problems,
     phases 5+ config and carry decel unchanged, reset keeps the setting

usage (repo dir): .venv/bin/python -I ../offline-checks/v710_check.py
Exit code 1 if any check fails.
"""
import json
import math
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WS)
sys.path.insert(0, WS + '/offline-checks')
import cup_v7_profile as prof  # noqa: E402
import v7_check as chk  # noqa: E402

FAIL = []


def check(ok, msg):
    if not ok:
        FAIL.append(msg)
        print('  FAIL', msg)


def attempts(name):
    p = os.path.join(WS, 'diagnostics', name + '.jsonl')
    return [r for r in (json.loads(l) for l in open(p)) if r.get('type') == 'attempt']


def part_a():
    print('A. phase 1 table from the V7.8-C2 records (handoff 2.4.37 section 1)')
    want = {1: (258, 266, 266, 267, 0.1030, 0.1042), 2: (243, 249, 249, 250, 0.1364, 0.1188), 3: (None, 285, 283, 286, 0.2975, 0.0962)}
    b, c = attempts('v78_seed505'), attempts('v79b_seed505')
    for rb, rc in zip(b, c):
        i = rb['attempt']
        pb = [x for x in rb['sm_post_log'] if x[1] <= 3]
        pc = [x for x in rc['sm_post_log'] if x[1] <= 3]
        check(pb == pc, f'attempt {i}: phases 1-4 post logs differ between V7.8-C2 and V7.9-B')
        m = rb['moves']['above_blue']
        ov = m['overshoot']
        d = ov['dir']
        P1 = [x for x in rb['sm_post_log'] if x[1] == 0]
        P2 = [x for x in rb['sm_post_log'] if x[1] == 1]
        al = lambda x: 1000 * (x[5] * d[0] + x[6] * d[1])
        bl = lambda x: 1000 * (x[8] * d[0] + x[9] * d[1])
        v_last3 = [al(P1[k]) - al(P1[k - 1]) for k in range(len(P1) - 3, len(P1))]
        drift = al(P2[0]) - al(P1[-1])
        # hand - blue along d at the peak reading (post-step of the step before the peak command step)
        rel = [al(x) - bl(x) for x in P1]
        k0 = ov['first_hand_over']
        v_hand = al(P1[k0 - 2]) - al(P1[k0 - 3])
        v_blue = bl(P1[k0 - 2]) - bl(P1[k0 - 3])
        g_last = (P1[-1][8], P1[-1][9])
        dev2 = [1000 * ((x[5] - g_last[0]) * d[0] + (x[6] - g_last[1]) * d[1]) for x in P2]
        k2 = max(range(len(dev2)), key=lambda j: dev2[j])
        w = want[i]
        got = (m.get('move_steps'), m.get('settle_step'), ov['first_hand_over'], ov['max_hand_step'], round(ov['max_hand_m'] * 1000, 4), round(drift, 4))
        check(got[1:] == w[1:] and (w[0] is None or got[0] == w[0]), f'attempt {i}: {got} vs handoff {w}')
        print(f'   attempt {i}: nominal arrival {got[0]} / changeover {got[1]}, first over {got[2]}, peak step {got[3]}, peak {ov["max_hand_m"] * 1000:.4f} mm; '
              f'last 3 along speeds {", ".join(f"{v:+.4f}" for v in v_last3)} mm/step; phase 2 first-step drift {drift:+.4f} mm; '
              f'at the first crossing hand {v_hand:+.4f} / blue {v_blue:+.4f} mm/step; hand - blue at the peak reading {rel[ov["max_hand_step"] - 2]:+.4f} mm; '
              f'phase 2 max along vs last phase 1 goal {dev2[k2]:.4f} mm at descent step {k2 + 1}; holds {m["holds"]}, length {m["length_mm"]} mm')


def part_b():
    print('B. nominal phase 1 steps, decel 45 -> 90 (recorded lengths, no holds / waiting)')
    for i, r in enumerate(attempts('v78_seed505'), 1):
        L = r['moves']['above_blue']['length_mm'] / 1000
        n45 = len(prof.plan(L, prof.V_PEAK, 30, 45)[0])
        n90 = len(prof.plan(L, prof.V_PEAK, 30, 90)[0])
        check(n45 == r['moves']['above_blue']['planned_steps'], f'attempt {i}: plan 45 {n45} vs recorded {r["moves"]["above_blue"]["planned_steps"]}')
        print(f'   attempt {i}: length {L * 1000:.3f} mm: {n45} -> {n90} steps (+{n90 - n45})')
    print(f'   decel time at 60 Hz 0.75 -> 1.50 s; full-shape length 45: {prof.full_length(prof.V_PEAK, 30, 45) * 1000:.1f} mm, '
          f'90: {prof.full_length(prof.V_PEAK, 30, 90) * 1000:.1f} mm')


def part_c():
    print('C. SCurveMove with n_dec = 90')
    vp = prof.V_PEAK
    for name, a, g in (('long 370 mm diagonal 3-D', [9.0, 6.307, 1.49], [8.870, 6.497, 1.20]),
                       ('short 30 mm', [9.0, 6.30, 1.30], [9.03, 6.30, 1.30]),
                       ('very short 3 mm', [9.0, 6.30, 1.30], [9.003, 6.30, 1.30])):
        for nd in (45, 90):
            m = prof.SCurveMove(a, g, n_acc=30, n_dec=nd, brake_steps=4)
            refs = [m.ref()]
            while not m.done:
                refs.append(m.step())
            st = [math.dist(refs[k], refs[k - 1]) for k in range(1, len(refs))]
            fr = [0.0] + [m.cum[k] for k in range(len(m.cum))]
            mono = all(fr[k] >= fr[k - 1] for k in range(1, len(fr)))
            check(mono and max(st) <= vp + 1e-12 and math.dist(refs[-1], g) < 1e-12, f'{name} dec {nd}: mono {mono}, max step {max(st)}, end')
            check(st[-1] < 1e-12 and st[-2] < 0.05 * vp, f'{name} dec {nd}: end speed {st[-2:]}')
            if nd == 90:
                print(f'   {name}: steps {m.planned_steps}, decel used {m.n_dec_used} (45 -> {prof.SCurveMove(a, g, n_acc=30, n_dec=45).n_dec_used}), '
                      f'max step {max(st) * 1000:.4f} mm, last two steps {st[-2] * 1000:.5f} / {st[-1] * 1000:.5f} mm')
    # moving goal: still ends on the latest goal, steps stay bounded (goal shift itself adds to the step)
    a, g = [9.0, 6.307, 1.49], [8.870, 6.497, 1.20]
    m = prof.SCurveMove(a, g, n_acc=30, n_dec=90, brake_steps=4)
    refs = [m.ref()]
    gg = list(g)
    k = 0
    while not m.done:
        k += 1
        gg = [gg[0] + 0.00001 * math.sin(k / 9), gg[1] + 0.00001 * math.cos(k / 7), gg[2]]
        m.update_goal(gg)
        refs.append(m.step())
    st = [math.dist(refs[j], refs[j - 1]) for j in range(1, len(refs))]
    check(math.dist(refs[-1], gg) < 1e-12 and max(st) <= vp + 0.0001, f'moving goal: end {math.dist(refs[-1], gg)}, max step {max(st)}')
    print(f'   moving goal (10 um/step wobble): ends on the latest goal, max commanded step {max(st) * 1000:.4f} mm')
    # guard hold in the decel: k frozen, then released
    m = prof.SCurveMove(a, g, n_acc=30, n_dec=90, brake_steps=4)
    while m.k < m.dec_start + 30:
        m.step()
    u = [x / m.length0 for x in prof._sub(g, a)]
    h = [g[j] - 0.0003 * u[j] for j in range(3)]
    hp = [g[j] - 0.0004 * u[j] for j in range(3)]
    k0 = m.k
    m.step(h, hp)
    held = (m.last_held, m.k == k0)
    hp2 = h
    h2 = [g[j] - 0.0003 * u[j] for j in range(3)]           # speed 0: release
    m.step(h2, hp2)
    check(held == (True, True) and not m.last_held and m.k == k0 + 1, f'guard hold / release {held} {m.last_held}')
    print('   guard hold in the 90-step decel keeps k, released at speed 0')
    mon = prof.OvershootMonitor([9.0, 6.3, 1.4], [9.0, 6.3, 1.2])
    check(mon.dir is None, 'vertical move has a horizontal direction')
    print('   vertical move: no horizontal direction (drift fallback, as before)')


def part_d():
    print('D. state machine (stub env): V7.8-C2 vs V7.8-C2 + p1_dec 90')
    try:
        import torch
    except ImportError:
        print('   skipped: torch not available')
        return
    chk._install_stub()
    import cup_sm_v7 as v7
    base = dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                along_damp=True, along_aw=True, along_tail=True, settle_mode='c2')
    sag = (0.0004, -0.003, -0.0015)
    for dt in (torch.float64, torch.float32):
        for name, blue, pink in (('carry +x', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            res = {}
            for nd in (45, 90):
                env = chk.StubEnv(blue, pink, [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag, dtype=dt)
                sm = v7.CupStackingStateMachineV7()
                sm.configure(**base, p1_dec=nd)
                sm.reset()
                acts, k = [], 0
                while not sm.is_episode_done and k < 4000:
                    a = sm.get_action(env)
                    acts.append(a[0, :3].tolist())
                    env.step(a)
                    sm.after_step(env)
                    sm.advance()
                    k += 1
                reasons = sm.finish_checks()
                res[nd] = (sm, acts, reasons)
            (s0, a0, r0), (s1, a1, r1) = res[45], res[90]
            tag = f'{str(dt)[-7:]} {name}'
            c0, c1 = s0.config_summary(), s1.config_summary()
            diff = sorted(k for k in c0 if c0[k] != c1[k])
            check(diff == ['above_blue', 'variant'] and c1['above_blue'] == dict(acc=30, dec=90) and c1['variant'] == 'custom'
                  and c1['carry'] == c0['carry'] and c1['brake_steps'] == 4 and c1['settle'] == c0['settle'] and c1['carry_first_brake'] is None,
                  f'{tag}: config diff {diff} {c1["above_blue"]} {c1["variant"]}')
            m0, m1 = s0.moves['above_blue'], s1.moves['above_blue']
            check(m1['dec'] == 90 and m1['planned_steps'] > m0['planned_steps'], f'{tag}: phase 1 planned {m0["planned_steps"]} -> {m1["planned_steps"]}')
            P = [x for x in s1.log if x[1] == 0]
            st = [math.dist(P[j][2:5], P[j - 1][2:5]) for j in range(1, len(P))]
            cs = s1.cmd_check_summary
            check(not cs['cmd_violated'] and s1.along['n_step_over'] == 0 and s1.along['infeasible'] == 0 and not s1.capped
                  and max(st) <= prof.V_PEAK + 0.0001 and s1.is_episode_done, f'{tag}: command / step / cap / done')
            ov0, ov1 = m0['overshoot'], m1['overshoot']
            print(f'   {tag}: config differs only in above_blue.dec (+ variant custom); phase 1 planned {m0["planned_steps"]} -> {m1["planned_steps"]}, '
                  f'changeover {m0.get("settle_step")} -> {m1.get("settle_step")}, holds {m0["holds"]} -> {m1["holds"]}, '
                  f'phase 1 past goal {ov0["max_hand_mm"]} -> {ov1["max_hand_mm"]} mm; carry past goal {s0.moves["carry"]["overshoot"]["max_hand_mm"]} -> '
                  f'{s1.moves["carry"]["overshoot"]["max_hand_mm"]} mm; steps {len(a0)} -> {len(a1)} (stub, not the robot)')
    s1.reset()
    check(s1.params['above_blue'] == (30, 90) and s1.config_summary()['variant'] == 'custom', 'reset lost the setting')
    print('   reset keeps p1_dec 90 (configure is kept across resets)')


part_a()
part_b()
part_c()
part_d()
print('RESULT', 'FAIL' if FAIL else 'PASS')
sys.exit(1 if FAIL else 0)
