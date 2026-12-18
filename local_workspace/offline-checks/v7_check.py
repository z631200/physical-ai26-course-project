"""Offline tests of the V7 motion profile (cup_v7_profile.py). No Isaac Sim.

usage (repo directory, ACT environment):
    .venv/bin/python -I ../offline-checks/v7_check.py [--v5 ../diagnostics/cup_v5_eval.jsonl]

What it checks (handoff section 2.4, step 1). It verifies the commanded reference only; whether the
real hand stops without overshoot can only be measured in the simulator.
  1. speed plans for 0, 10, 50, 67.5 (and +-0.1), 150, 300 mm: exact length, monotone progress,
     never past the goal, zero end speed, peak <= 1.8 mm/step, bounded accel and jerk, step counts
  2. diagonal 3D moves: the reference stays on the straight line and never passes the goal plane
  3. goal updates while moving (cups settling): smooth blend, ends on the final goal, no overshoot
  4. hand guard: never moves the reference backwards or past the goal (toy hand model, see below)
  5. the monitor on V5 recordings reproduces the handoff's carry overshoot (median 7.4 mm)
  6. step estimates from the real V5 starts and goals (50 episodes) against the 1200-step limit
  7. cup_sm_v7 phase logic on a stub env with toy dynamics (imports work, all 8 phases run,
     overshoot summaries and reject reasons are filled); toy numbers say nothing about the robot
  V7.1 (handoff 2.4): 1b/2b repeat 1/2 with a 150-step decel (no-cruise limit 162 mm), 6 estimates
  both variants, 7 also runs V7.1, checks the paired post-step log, per-segment metrics, the
  Jacobian velocity plumbing, end reasons, and the new cap rule (reference arrived, hand not settled)
  V7.2 (handoff 2.4.3, lateral feedback in the carry):
  8. LateralFeedback on S-curve moves with a static-offset hand and with the toy hand: off = command is
     the reference; on: right sign for both sides, +x / -x / diagonals, no along or z change, zero in
     accel and cruise, ramp-in, limit, rate, speed limit, hold freeze, short moves, no basis (MIN_XY)
  9. cup_sm_v7 on the stub env with a sag while the cup is held: V7.1 vs V7.2 (same run otherwise),
     command never past the goal, b frozen into place / release / retreat without a jump, reset clears
  V7.3 (handoff 2.4.6):
  10. StrictCommand: zero, +-tiny, "shows 0.0000 mm but is positive", ~9 m world coordinates, float32 and
      float64, +x / -x / diagonals, V7.2 construction vs fix, reference past goal, a real overshoot that the
      fix must not hide, tensor mismatch
  11. ProgressLimiter: never ahead = original stepping exactly, guard first, decel only, monotone, never past
      the goal, bounded step and recovery, short moves; guard off = stress case (can creep); guard on (recorder
      setting) = multiplier >= smoothstep(4/12) = 0.259 (handoff 2.4.9)
  12. cup_sm_v7 on the stub env in float32 and float64: legacy = V7.2, strict keeps the commands, V7.3-A
      sends only commands that pass the exact check, V7.3-B, phases 6-8 metrics, reset
  V7.4 (handoff 2.4.10):
  13. AlongFeedback with a static-offset hand and the toy hand: +x / -x / diagonals, steady lead converges
      to the lead (integral), saturation at 1 mm, lag -> stays 0, lead then lag (release), rate, hold freeze,
      combined step limit, inside the original interval on short moves, no basis, lateral unchanged, no z,
      freeze into the next phase
  14. cup_sm_v7 on the stub env (float32 / float64) with a sag that has an along part: V7.3-A vs V7.4, exact
      command check, a and b frozen after the carry, no jump into the place, reset, refused combinations
  V7.5-A (handoff 2.4.12):
  15. hold rule: exact a_goal = a_entry + min(0.2 mm, w p), p recomputed (never summed), 27-step hold stays at
      a_entry + 0.2 mm, cap 1 mm, no forward speed / no previous reading -> frozen, reference and b frozen,
      leaving the hold resumes V7.4 without a jump, a new hold takes a new a_entry, +x / -x / diagonal, short
      move; toy hand with the guard: V7.4 vs V7.5-A
  16. cup_sm_v7 on the stub env (float32 / float64): V7.4 vs V7.5-A, exact command check, hold windows,
      freeze after the carry, reset, refused combination
  V7.5-B (handoff 2.4.14, Ki 0.10, hold freeze kept):
  17. fixed leads: same limit as Ki 0.20 (a -> min(lead, 1 mm)), slower; toy hand with the guard Ki 0.20 vs 0.10;
      state machine: variant name, command check, Ki 0.20 path unchanged
  V7.6 (handoff 2.4.17, Ki 0.10 + hold rule):
  18. hold rule with Ki 0.10 (same arithmetic, 27-step cap, release at Ki 0.10, second window), toy hand
      V7.5-B / V7.5-A / V7.6; state machine float32/64 x 2 directions: same commands as V7.5-B up to the first
      hold-rule step, command check, windows <= 0.2 mm, freeze after the carry, reset
  V7.7-A (handoff 2.4.21 section 3, along speed damping after the first hold):
  19. exact I / D split (D = clip(Kv w u), I += clip(Ki w e), a = I + D, |da| <= 0.05 mm), identical to V7.6 before
      the first release, constant speed difference -> constant D (no build-up), u = 0 -> D = 0, sign, lag,
      missing history, re-entering / leaving a hold, +x / -x / diagonal / short; toy hand V7.6 vs V7.7-A; state
      machine float32/64 x 2 directions: same commands as V7.6 before the first damped step, command check, reset
  V7.7-B (handoff 2.4.21 section 4, integral anti-windup on top of V7.7-A):
  20. exact e_I = max(0, e + 4u) only for a shrinking lead after the first release, else e; the 2.4.21 example
      (e 1.028, u -0.157 -> +0.040 mm); same as V7.7-A before the release; works without damping (V7.6 base);
      toy hand V7.7-A vs V7.7-B; state machine float32/64 x 2 directions, command check, reset, refusals
  V7.7-C (handoff 2.4.26, carry changeover rule on V7.7-B):
  21. B / C1 / C2 counters on synthetic readings: speed and da at and just past the limits (both signs), two passes
      then a miss, a hold, no previous reading, short move (no direction -> B); the mode alone picks the end;
      state machine float32/64 x 2 directions: mode b = V7.7-B step for step, C1 / C2 commands equal to B up to
      B's changeover, logged counters recomputed from the logged fields, no jump into the place, a forced 400-step
      cap, reset, refusals
  V7.8 (handoff 2.4.29, tail integral gain on V7.7-B):
  22. R = 13 / 12 / 0, gain 0.03 only for R <= 12 after the first release on non-held steps, exact dI, I / D / a
      carried over, holds keep R (k frozen), no release -> V7.7-B, toy hand long wait V7.7-B vs V7.8; state machine
      float32/64 x 2 directions x settle b / c2: same commands as V7.7-B / V7.7-C2 before the first tail step,
      command check, columns, reset, refusals
  V7.9 (handoff 2.4.32, first carry guard window look-ahead H on V7.8-C2):
  23. H only for the first window that starts in the decel, kept across the window (s - 4v > 0 inside it), back to
      4 afterwards, a pre-decel window counts as the first, v = 0, equality, missing hand ends a window, short move;
      state machine float32/64 x 2 directions: same commands as V7.8-C2 up to the first H=6 hold, phase 1 and the
      along feedback keep 4, guard_log columns, variant, reset, refusals
  V7.9-B (handoff 2.4.34, H = 5, no code change):
  24. same unit cases with H = 5 (s = 5v holds, 4v < s < 5v held only in the first decel window, back to 4),
      state machine float32/64 x 2 directions: variant custom with carry_first_brake 5, same commands as V7.8-C2
      up to the first H=5-only hold, phase 1 / along feedback / later windows keep 4
Exit code 1 if any check fails.
"""
import json
import math
import os
import statistics as st
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import cup_v7_profile as prof  # noqa: E402

FAILS = []


def check(cond, msg):
    if not cond:
        FAILS.append(msg)
        print('  FAIL', msg)
    return cond


def mm(v):
    return round(v * 1000, 3)


# ---------------------------------------------------------------- 1. speed plans
def test_plans(n_dec=prof.N_DEC, label='1. speed plans, V7.0 (accel 30 / decel 45)'):
    print(f'{label} (mm, mm/step)')
    lf = prof.full_length(n_dec=n_dec)
    # peak acceleration of a long move, per step^2; short moves must not exceed it (5 % rounding margin)
    long_steps = prof.plan_steps(0.300, n_dec=n_dec)
    a_long = max(abs(b - a) for a, b in zip([0.0] + long_steps, long_steps))
    print(f'   continuous accel / decel distance {mm(prof.V_PEAK * prof.N_ACC / 2)} / {mm(prof.V_PEAK * n_dec / 2)}, '
          f'no-cruise limit {mm(lf)}')
    print('   length   steps  peak    first   last  max_accel  max_jerk  past_goal')
    lengths = sorted({0.0, 1e-5, 0.010, 0.050, 0.0675, lf - 1e-4, lf, lf + 1e-4, 0.150, 0.300, 0.417})
    for L in lengths:
        steps = prof.plan_steps(L, n_dec=n_dec)
        cum = prof.cumulative(steps, L)
        if L == 0:
            check(steps == [] and cum == [], 'zero length should give no steps')
            print(f'   {mm(L):7.3f}      0  (stays put)')
            continue
        v = [0.0] + steps
        acc = [b - a for a, b in zip(v, v[1:])]
        jerk = [b - a for a, b in zip(acc, acc[1:])]
        check(abs(sum(steps) - L) < 1e-12, f'{mm(L)} mm: steps sum {sum(steps)}')
        check(cum[-1] == L, f'{mm(L)} mm: end {cum[-1]}')
        check(all(b >= a for a, b in zip(cum, cum[1:])), f'{mm(L)} mm: progress not monotone')
        check(max(cum) <= L, f'{mm(L)} mm: progress past the goal')
        check(steps[-1] == 0.0, f'{mm(L)} mm: last step speed {steps[-1]}')
        check(max(steps) <= prof.V_PEAK * (1 + 1e-9), f'{mm(L)} mm: peak {max(steps)}')
        check(steps[0] <= 0.02 * prof.V_PEAK, f'{mm(L)} mm: first step {steps[0]} too fast for a start from rest')
        check(max(abs(x) for x in acc) <= a_long * 1.05, f'{mm(L)} mm: accel {max(abs(x) for x in acc)} > long {a_long}')
        print(f'   {mm(L):7.3f}  {len(steps):5d}  {mm(max(steps)):5.3f}  {mm(steps[0]):6.4f}  {mm(steps[-1]):4.1f}'
              f'  {mm(max(abs(x) for x in acc)):8.4f}  {mm(max(abs(x) for x in jerk)) if jerk else 0:8.5f}  {max(cum) > L}')


# ---------------------------------------------------------------- 2. diagonal moves
def line_dev(p, a, b):
    d = [y - x for x, y in zip(a, b)]
    n = math.sqrt(sum(c * c for c in d))
    t = sum((pi - ai) * di for pi, ai, di in zip(p, a, d)) / (n * n)
    q = [ai + t * di for ai, di in zip(a, d)]
    return math.dist(p, q)


def run_move(start, goal, goal_fn=None, hand_fn=None, extra=20, n_dec=prof.N_DEC):
    move = prof.SCurveMove(start, goal, n_dec=n_dec, brake_steps=0 if hand_fn is None else prof.BRAKE_STEPS)
    mon = prof.OvershootMonitor(start, goal)
    refs, fracs, hands = [], [], []
    hand = hand_prev = None
    for i in range(move.planned_steps + extra):
        if goal_fn is not None:
            g = goal_fn(i, goal)
            move.update_goal(g)
            mon.update_goal(g)
        ref = move.step(hand, hand_prev)
        if hand_fn is not None:
            hand_prev = hand
            hand = hand_fn(ref)
        refs.append(ref)
        fracs.append(move.frac)
        mon.update(ref, hand if hand is not None else ref)
        hands.append(hand)
    return move, mon, refs, fracs, hands


def test_diagonal(n_dec=prof.N_DEC, label='2. diagonal 3D moves, V7.0 (reference only)'):
    print(label)
    cases = {
        'phase 1 like: 0.12 m xy, 0.29 m down': ([8.99, 6.30, 1.49], [8.90, 6.38, 1.20]),
        'carry like: 0.20 m along +x': ([8.90, 6.45, 1.20], [9.10, 6.45, 1.20]),
        'carry like: oblique -x +y 0.15 m': ([9.05, 6.40, 1.20], [8.93, 6.49, 1.20]),
        'vertical only (no xy direction)': ([9.00, 6.40, 1.40], [9.00, 6.40, 1.20]),
    }
    for name, (a, b) in cases.items():
        move, mon, refs, fracs, _ = run_move(a, b, n_dec=n_dec)
        dev = max(line_dev(r, a, b) for r in refs)
        s = mon.summary()
        check(math.dist(refs[-1], b) < 1e-12, f'{name}: does not end on the goal')
        check(dev < 1e-9, f'{name}: leaves the straight line by {dev}')
        check(all(y >= x for x, y in zip(fracs, fracs[1:])), f'{name}: progress not monotone')
        if s['dir'] is not None:
            check(s['max_ref_mm'] <= 0, f'{name}: reference passes the goal by {s["max_ref_mm"]} mm')
        print(f'   {name}: {move.planned_steps} steps, line deviation {dev:.1e} m, '
              f'max ref past goal {s["max_ref_mm"]} mm, dir {s["dir"]}')


# ---------------------------------------------------------------- 3. goal updates
def test_goal_updates():
    print('3. goal moves during the first steps (cups settling)')
    a, b = [8.99, 6.30, 1.49], [8.90, 6.38, 1.20]

    def settle(i, g):   # goal drifts 2 mm in x and 1.5 mm in z over 15 steps, then stays
        t = min(i, 15) / 15
        return [g[0] + 0.002 * t, g[1], g[2] - 0.0015 * t]

    def late(i, g):     # a late 1 mm shift backwards along the path (worst case for a blend)
        return [g[0] + (0.001 if i > 150 else 0.0), g[1] - (0.001 if i > 150 else 0.0), g[2]]

    for name, fn in [('settling 2 mm', settle), ('late 1.4 mm backwards', late)]:
        move, mon, refs, fracs, _ = run_move(a, b, fn)
        final = fn(10 ** 6, b)
        jumps = [math.dist(p, q) for p, q in zip(refs, refs[1:])]
        s = mon.summary()
        check(math.dist(refs[-1], final) < 1e-12, f'{name}: does not end on the final goal')
        check(s['max_ref_mm'] <= 1e-9, f'{name}: reference passes the goal by {s["max_ref_mm"]} mm')
        check(max(jumps) <= prof.V_PEAK * 1.05, f'{name}: step {max(jumps)} above the speed limit')
        print(f'   {name}: {len(move.goal_updates)} goal updates, total shift '
              f'{mm(sum(x for _, x in move.goal_updates))} mm, largest step {mm(max(jumps))} mm, '
              f'max ref past goal {s["max_ref_mm"]} mm')


# ---------------------------------------------------------------- 4. hand guard
class ToyHand:
    """Toy second-order hand that lags its reference. NOT the Franka: tuned only to lag ~15 mm at
    1.8 mm/step and to overshoot after a sudden stop, so the guard logic gets exercised."""

    def __init__(self, p, kp=0.03, kd=0.25):
        self.p, self.v, self.kp, self.kd = list(p), [0.0, 0.0, 0.0], kp, kd

    def __call__(self, ref):
        a = [self.kp * (r - p) - self.kd * v for r, p, v in zip(ref, self.p, self.v)]
        self.v = [v + x for v, x in zip(self.v, a)]
        self.p = [p + v for p, v in zip(self.p, self.v)]
        return list(self.p)


def constant_speed(start, goal, n_extra=150):
    L = math.dist(start, goal)
    n = math.ceil(L / prof.V_PEAK)
    out = []
    for i in range(1, n + 1 + n_extra):
        f = min(i * prof.V_PEAK / L, 1.0)
        out.append([s + f * (g - s) for s, g in zip(start, goal)])
    return out


def test_guard():
    print('4. hand guard with a toy hand model (sanity only, not the robot)')
    a, b = [8.90, 6.45, 1.20], [9.10, 6.45, 1.20]
    toy = ToyHand(a)
    mon = prof.OvershootMonitor(a, b)
    lag = 0
    for i, r in enumerate(constant_speed(a, b)):
        h = toy(r)
        mon.update(r, h)
        if i == 80:
            lag = r[0] - h[0]
    print(f'   constant 1.8 mm/step: toy lag {mm(lag)} mm, toy hand past goal {mon.summary()["max_hand_mm"]} mm')
    for guard in (False, True):
        toy = ToyHand(a)
        move, mon, refs, fracs, hands = run_move(a, b, hand_fn=toy if guard else None, extra=150)
        if not guard:      # same toy hand, driven by the unguarded reference
            toy, mon = ToyHand(a), prof.OvershootMonitor(a, b)
            for r in refs:
                mon.update(r, toy(r))
        s = mon.summary()
        check(all(y >= x for x, y in zip(fracs, fracs[1:])), f'guard {guard}: progress not monotone')
        check(s['max_ref_mm'] <= 0, f'guard {guard}: reference passes the goal')
        check(math.dist(refs[-1], b) < 1e-12, f'guard {guard}: does not end on the goal')
        print(f'   S-curve, guard {"on " if guard else "off"}: {move.planned_steps} planned + {move.holds} held steps, '
              f'toy hand past goal {s["max_hand_mm"]} mm')


# ---------------------------------------------------------------- 5 and 6. V5 recordings
def v5_moves(path):
    rows = [json.loads(l) for l in open(path)]
    out = []
    for r in rows:
        if r.get('type') != 'attempt' or 'sm_log' not in r:
            continue
        log = r['sm_log']
        ph = [x[1] for x in log]
        seg = {}
        for p in (0, 4):
            idx = [i for i, q in enumerate(ph) if q == p]
            ref0 = log[idx[0]][2:5]
            goal = log[idx[-1]][2:5]               # the reference stands on its goal at the end
            seg[p] = (idx, ref0, goal)
        out.append((r, log, ph, seg))
    return out


def test_v5(path):
    print(f'5. monitor on the V5 recording {os.path.basename(path)} (hand overshoot, existing data)')
    data = v5_moves(path)
    over = {0: [], 4: []}
    for r, log, ph, seg in data:
        for p in (0, 4):
            idx, ref0, goal = seg[p]
            # V5 starts the carry from the reference, which stands on the lift goal
            mon = prof.OvershootMonitor(ref0, goal)
            for i in idx + [idx[-1] + 1]:
                if i < len(log):
                    mon.update(log[i][2:5], log[i][5:8])
            over[p].append(mon.summary()['max_hand_mm'])
    for p, name in ((0, 'phase 1 above blue'), (4, 'carry')):
        v = sorted(over[p])
        print(f'   {name}: hand past goal min / median / max {v[0]:.1f} / {st.median(v):.1f} / {v[-1]:.1f} mm, '
              f'{sum(x > 0 for x in v)}/{len(v)} episodes > 0')
    c = sorted(over[4])
    check(abs(st.median(c) - 7.4) < 0.6, f'carry median {st.median(c):.2f} mm differs from the handoff 7.4 mm')

    for carry_dec, name in ((prof.N_DEC, 'V7.0'), (150, 'V7.1')):
        estimate(data, carry_dec, name)


def estimate(data, carry_dec, name):
    print(f'6. step estimates on the 50 V5 starts and goals, {name} (phase 1 decel {prof.N_DEC}, carry decel {carry_dec})')
    extra, plans, totals = {0: [], 4: []}, {0: [], 4: []}, []
    for r, log, ph, seg in data:
        delta = 0
        for p in (0, 4):
            idx, ref0, goal = seg[p]
            L = math.dist(ref0, goal)
            n_s = len(prof.plan_steps(L, n_dec=carry_dec if p == 4 else prof.N_DEC))
            n_c = math.ceil(L / prof.V_PEAK)
            plans[p].append(n_s)
            extra[p].append(n_s - n_c)
            delta += n_s - n_c
        totals.append(len(log) + delta)
    for p, name in ((0, 'phase 1'), (4, 'carry')):
        print(f'   {name}: S-curve plan {min(plans[p])}-{max(plans[p])} steps (median {st.median(plans[p])}), '
              f'{min(extra[p])}-{max(extra[p])} more than constant speed')
    print(f'   V5 episode length + S-curve extra: {min(totals)}-{max(totals)} steps (median {st.median(totals)}); '
          f'V5 has fixed holds that V6/V7 replace by state-based ends, so V7 should come out shorter')
    check(max(totals) <= 1200, f'{name}: estimated episode {max(totals)} steps > 1200')
    print(f'   longest estimate leaves {1200 - max(totals)} steps to the 1200-step limit')



# ---------------------------------------------------------------- 7. state machine logic, stub env
def _install_stub():
    """A stand-in for the course state machine module, so cup_sm_v7 imports without Isaac Sim."""
    import types
    import torch
    mod = types.ModuleType('simulator.datagen.state_machine.cup_stacking')
    mod._GRIPPER_OPEN, mod._GRIPPER_CLOSE = 1.0, -1.0
    mod._BLUE_CUP_NAME, mod._PINK_CUP_NAME = 'blue_cup', 'pink_cup'
    mod._constant_gripper = lambda n, dev, v: torch.full((n, 1), v)

    class Base:
        def __init__(self):
            self._events_dt = [1]
            self.reset()

        def reset(self):
            self._step_count, self._episode_done, self._event = 0, False, 0
            self._initial_ee_pos_w = None
            self._gripper_down_yaw_offset_w = None

        def advance(self):           # same timeline logic as the course state machine
            if self._episode_done:
                return
            self._step_count += 1
            if self._step_count < self._events_dt[self._event]:
                return
            self._event += 1
            self._step_count = 0
            if self._event >= len(self._events_dt):
                self._episode_done = True

        @property
        def is_episode_done(self):
            return self._episode_done

        def _ee_pos_w(self, robot):
            return robot.ee

        def _gripper_down_quat_w(self, robot, n, dev, dtype):
            return torch.zeros(n, 4)

        def _joint_position_franka_action(self, env, ref, quat, grip):
            return torch.cat([ref, grip], dim=-1)

        _arm_joint_ids = list(range(7))

        def _ee_jacobian_root(self, robot):   # stub: the first three joint velocities are the hand velocity
            j = torch.zeros(1, 6, 7, dtype=torch.float64)
            j[0, :3, :3] = torch.eye(3)
            return j

    mod.matrix_from_quat = lambda q: torch.eye(3, dtype=torch.float64).unsqueeze(0)
    mod.CupStackingStateMachine = Base
    for name in ('simulator', 'simulator.datagen', 'simulator.datagen.state_machine'):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules['simulator.datagen.state_machine.cup_stacking'] = mod


class StubEnv:
    """Toy scene: the hand is ToyHand, the blue cup rides in a closed gripper, rests on the pink cup."""

    def __init__(self, blue, pink, hand, kp=0.03, kd=0.25, bias=(0.0, 0.0, 0.0), held_bias=(0.0, 0.0, 0.0), dtype=None):
        import torch
        self.torch = torch
        self.dtype = dtype or torch.float64
        self.bias = list(bias)     # constant error of the reported hand position (forces a cap)
        self.held_bias = list(held_bias)   # the hand really sits this far off its command while holding the cup
        self.toy = ToyHand(hand, kp, kd)
        self.width = 0.08
        self.held = None
        self.blue, self.pink = list(blue), list(pink)
        ns = lambda **k: type('NS', (), k)()
        self.robot = ns(ee=None, data=ns(joint_names=['panda_finger_joint1', 'panda_finger_joint2'], joint_pos=None,
                                       root_quat_w=self.torch.zeros(1, 4), body_names=['panda_hand', 'panda_leftfinger',
                                                                                       'panda_rightfinger'], body_pos_w=None))
        self.scene = {'robot': self.robot, 'blue_cup': ns(data=ns(root_pos_w=None)),
                      'pink_cup': ns(data=ns(root_pos_w=None))}
        self.num_envs, self.device = 1, 'cpu'
        self._sync()

    def _sync(self):
        t = self.torch
        self.robot.ee = t.tensor([[p + b for p, b in zip(self.toy.p, self.bias)]], dtype=self.dtype)
        e = self.robot.ee[0].tolist()
        self.robot.data.body_pos_w = t.tensor([[e, [e[0], e[1] + self.width / 2, e[2] - 0.05],
                                                [e[0], e[1] - self.width / 2, e[2] - 0.05]]], dtype=self.dtype)
        self.scene['blue_cup'].data.root_quat_w = t.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=self.dtype)
        self.scene['pink_cup'].data.root_quat_w = t.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=self.dtype)
        self.robot.data.joint_vel = t.tensor([[v * 60 for v in self.toy.v] + [0.0] * 4], dtype=t.float64)
        self.robot.data.joint_pos = t.tensor([[self.width / 2, self.width / 2]], dtype=t.float64)
        self.scene['blue_cup'].data.root_pos_w = t.tensor([self.blue], dtype=self.dtype)
        self.scene['pink_cup'].data.root_pos_w = t.tensor([self.pink], dtype=self.dtype)

    def step(self, action):
        a = action[0].tolist()
        ref, grip = a[:3], a[3]
        if grip < 0:
            self.width = max(0.052, self.width - 0.006)
            if self.held is None and self.width <= 0.0521 and abs(self.toy.p[2] - self.blue[2] - 0.068) < 0.004:
                self.held = [b - h for b, h in zip(self.blue, self.toy.p)]
        else:
            self.width = min(0.08, self.width + 0.006)
            self.held = None
        floor = None
        if self.held is not None:     # the held cup cannot go through the pink cup when over it
            over = math.hypot(self.toy.p[0] + self.held[0] - self.pink[0], self.toy.p[1] + self.held[1] - self.pink[1]) < 0.03
            if over:
                floor = self.pink[2] + 0.092 - self.held[2]
        self.toy(ref if self.held is None else [r + b for r, b in zip(ref, self.held_bias)])
        if floor is not None and self.toy.p[2] < floor:
            self.toy.p[2], self.toy.v[2] = floor, 0.0
        if self.held is not None:
            self.blue = [h + o for h, o in zip(self.toy.p, self.held)]
        self._sync()


def test_state_machine():
    print('7. V7 state machine on a stub env (toy dynamics; checks phase logic, not the robot)')
    try:
        import torch  # noqa: F401
    except ImportError:
        print('   skipped: torch not available')
        return
    _install_stub()
    sys.modules.pop('cup_sm_v7', None)
    import cup_sm_v7 as v7
    cases = [('V7.0 carry +x 0.2 m, toy hand', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0], 0.03, 0.25, 45),
             ('V7.0 carry -x +y, toy hand', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0], 0.03, 0.25, 45),
             ('V7.0 springy toy hand (overshoots)', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0], 0.05, 0.12, 45),
             ('V7.1 carry +x 0.2 m, toy hand', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0], 0.03, 0.25, 150),
             ('V7.1 springy toy hand', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0], 0.05, 0.12, 150)]
    for name, blue, pink, kp, kd, carry_dec in cases:
        env = StubEnv(blue, pink, [8.99, 6.31, 1.49], kp, kd)
        sm = v7.CupStackingStateMachineV7()
        sm.configure(carry_dec=carry_dec)
        sm.reset()
        steps = run_episode(sm, env)
        reasons = sm.finish_checks()
        check(sm.variant == ('V7.1' if carry_dec == 150 else 'V7.0'), f'{name}: variant {sm.variant}')
        check(sm.moves['carry']['dec'] == carry_dec and sm.moves['above_blue']['dec'] == prof.N_DEC,
              f'{name}: decel per phase {sm.moves["above_blue"]["dec"]} / {sm.moves["carry"]["dec"]}')
        check(len(sm.post_log) == len(sm.log), f'{name}: {len(sm.post_log)} paired rows for {len(sm.log)} commands')
        check(len(sm.end_reasons) == 8 and 'cap' not in sm.end_reasons, f'{name}: end reasons {sm.end_reasons}')
        check(sorted(sm.segments) == [str(i) for i in range(8)], f'{name}: segments {sorted(sm.segments)}')
        check(sm.jac_check is not None and sm.jac_check['p95_mm_per_step'] < 0.1,
              f'{name}: Jacobian velocity check {sm.jac_check}')
        for ph in ('1', '5'):
            check('cross_prev_goal_max_mm' in sm.segments[ph], f'{name}: no descent metrics for phase {int(ph) + 1}')
        ph = [r[1] for r in sm.log]
        check(sm.is_episode_done, f'{name}: episode did not finish')
        check(sorted(set(ph)) == list(range(8)), f'{name}: phases run {sorted(set(ph))}')
        for kind in v7.SCURVE_KINDS:
            check('overshoot' in sm.moves.get(kind, {}), f'{name}: no overshoot summary for {kind}')
        carry = sm.moves['carry']
        stacked = abs(env.blue[0] - env.pink[0]) <= 0.02 and abs(env.blue[1] - env.pink[1]) <= 0.02
        seg = sm.segments
        print(f'   {name}: {steps} steps, phases {sm.phase_steps}, capped {sm.capped}, '
              f'carry {carry["length_mm"]} mm in {carry.get("move_steps")} steps (+{carry.get("holds")} held), '
              f'hand past goal p1 {sm.moves["above_blue"]["overshoot"]["max_hand_mm"]} / carry '
              f'{carry["overshoot"]["max_hand_mm"]} mm, stacked {stacked}, reject {reasons}')
        print(f'      descent drift along p2 {seg["1"]["drift_along_max_mm"]} / p6 {seg["5"]["drift_along_max_mm"]} mm, '
              f'carry lateral {seg["4"]["lat_max_mm"]} mm, end v {seg["4"].get("end_v_along")} vs jac '
              f'{seg["4"].get("end_vjac_along")} mm/step, jac check {sm.jac_check}')

    # cap rule: the reference arrives but the reported hand stays 5 mm off, so phase 1 never settles
    env = StubEnv([8.90, 6.45, 1.0], [9.10, 6.45, 1.0], [8.99, 6.31, 1.49], bias=(0.005, 0.0, 0.0))
    sm = v7.CupStackingStateMachineV7()
    sm.reset()
    run_episode(sm, env)
    reasons = sm.finish_checks()
    check(0 in sm.capped and 0 not in sm.capped_v70, f'cap case: capped {sm.capped}, V7.0 rule {sm.capped_v70}')
    check(any('hand not settled' in r for r in reasons), f'cap case: reasons {reasons}')
    print(f'   cap case (hand 5 mm off): end reasons {sm.end_reasons[:2]}, capped {sm.capped}, '
          f'V7.0 rule would list {sm.capped_v70}, reject {reasons[:1]}')


# ---------------------------------------------------------------- 8. V7.2 lateral feedback
def run_lateral(start, goal, bias_mm, enabled=True, toy=False, extra=250, n_dec=150, held=(), v_max=prof.V_PEAK,
                guard=False):
    """Drive a carry: the hand sits at the previous command + a fixed world offset (or a toy hand that follows
    command + offset). Returns per-step rows (ref, hand read before the command, cmd, b) and the objects."""
    move = prof.SCurveMove(start, goal, n_dec=n_dec, brake_steps=prof.BRAKE_STEPS if guard else 0)
    lat = prof.LateralFeedback(start, goal, enabled, v_max=v_max)
    B = [v / 1000 for v in bias_mm]
    th = ToyHand([s + b for s, b in zip(start, B)]) if toy else None
    hand, hand_prev, rows = [s + b for s, b in zip(start, B)], None, []
    for i in range(move.planned_steps + extra):
        ref = move.step(hand if guard else None, hand_prev if guard else None)
        if i in held:                      # pretend the guard held this step
            move.last_held = True
        cmd = lat.step(move, ref, hand)
        rows.append((ref, hand, cmd, lat.b, move.k))
        hand_prev = hand
        hand = th([c + b for c, b in zip(cmd, B)]) if toy else [c + b for c, b in zip(cmd, B)]
    return rows, move, lat


def test_lateral():
    print('8. V7.2 lateral feedback (pure Python; static-offset hand and toy hand, not the robot)')
    kp, lim, rate = prof.LateralFeedback.KP, prof.LateralFeedback.LIMIT, prof.LateralFeedback.RATE
    z = 1.16
    lines = [('+x 200 mm', [8.90, 6.45, z], [9.10, 6.45, z]), ('-x 200 mm', [9.10, 6.45, z], [8.90, 6.45, z]),
             ('diag (0.91,-0.41) 250 mm', [8.90, 6.50, z], [8.90 + 0.25 * 0.91032, 6.50 - 0.25 * 0.4139, z]),
             ('diag (-0.6,0.8) 120 mm', [9.05, 6.30, z], [9.05 - 0.072, 6.30 + 0.096, z])]
    print('   case                              bias side  b end   hand lat end  max|db|  max|c step|  along/z change  b before decel')
    for name, a, g in lines:
        d = [(g[0] - a[0]) / math.dist(a[:2], g[:2]), (g[1] - a[1]) / math.dist(a[:2], g[:2])]
        n = [-d[1], d[0]]
        for side in (-1, 1):
            bias = [1000 * (side * 0.003 * n[0] + 0.0005 * d[0]), 1000 * (side * 0.003 * n[1] + 0.0005 * d[1]), -5.0]
            off, _, _ = run_lateral(a, g, bias, enabled=False)
            check(all(r[2] == r[0] for r in off), f'{name}: off, the command differs from the reference')
            rows, move, lat = run_lateral(a, g, bias)
            along = max(abs((r[2][0] - r[0][0]) * d[0] + (r[2][1] - r[0][1]) * d[1]) for r in rows)
            dz = max(abs(r[2][2] - r[0][2]) for r in rows)
            dbs = [abs(y[3] - x[3]) for x, y in zip(rows, rows[1:])]
            cst = [math.dist(x[2], y[2]) for x, y in zip(rows, rows[1:])]
            pre = max(abs(r[3]) for r in rows if r[4] <= move.dec_start)
            b_end = rows[-1][3]
            hand_lat = (rows[-1][1][0] - rows[-1][0][0]) * n[0] + (rows[-1][1][1] - rows[-1][0][1]) * n[1]
            expect = -kp * side * 0.003 / (1 + kp)                # steady state of P feedback on a fixed offset
            check(b_end * side < 0, f'{name} side {side}: b {mm(b_end)} mm has the wrong sign')
            check(abs(b_end - expect) < 2e-5, f'{name} side {side}: b {mm(b_end)} mm, expected {mm(expect)}')
            check(along < 1e-12 and dz == 0, f'{name}: command changes along {along} / z {dz}')
            check(max(dbs) <= rate * (1 + 1e-9), f'{name}: b changes {mm(max(dbs))} mm in one step')
            check(max(cst) <= prof.V_PEAK * (1 + 1e-9), f'{name}: command step {mm(max(cst))} mm')
            check(pre == 0, f'{name}: b {mm(pre)} mm before the decel')
            check(abs(hand_lat) < 0.003 * (1 - kp / (1 + kp)) + 2e-5, f'{name}: hand lateral {mm(hand_lat)} mm')
            print(f'   {name:<33} {"left " if side > 0 else "right"}    {mm(b_end):+6.3f}  {mm(hand_lat):+7.3f}       '
                  f'{mm(max(dbs)):.3f}    {mm(max(cst)):.3f}        {along:.0e} / {dz:.0e}     {mm(pre)}')
    # ramp-in: w over the decel steps (V7.1 carry decel 150: 20-step ramp)
    a, g = lines[0][1], lines[0][2]
    rows, move, lat = run_lateral(a, g, [0, -3, 0])
    m2 = prof.SCurveMove(a, g, n_dec=150)
    ws = []
    for _ in range(m2.planned_steps):
        m2.step()
        ws.append(lat.weight(m2))
    first = next(i for i, w in enumerate(ws) if w > 0)
    check(first == m2.dec_start and ws[first + 19] == 1.0 and ws[first + 18] < 1, f'ramp: first {first} vs decel {m2.dec_start}')
    check(m2.n_dec_used == 150, f'ramp: decel steps {m2.n_dec_used}')
    print(f'   ramp-in: decel starts at planned step {m2.dec_start + 1} of {m2.planned_steps}, w = '
          f'{", ".join(f"{w:.3f}" for w in ws[first:first + 4])} ... 1 after 20 steps')
    # limit: an 8 mm lateral offset saturates at 2 mm
    rows, move, lat = run_lateral(a, g, [0, -8, 0])
    check(abs(rows[-1][3] - lim) < 1e-12 and lat.count['limit_clips'] > 0, f'limit: b {mm(rows[-1][3])} mm')
    print(f'   limit: 8 mm offset -> b {mm(rows[-1][3])} mm, {lat.count["limit_clips"]} limited steps, {lat.count["rate_clips"]} rate-limited')
    # hold freeze: steps pretending the guard held keep b
    m3 = prof.SCurveMove(a, g, n_dec=150)
    held = set(range(m3.dec_start + 30, m3.dec_start + 40))
    rows, move, lat = run_lateral(a, g, [0, -3, 0], held=held)
    frozen = all(rows[i][3] == rows[i - 1][3] for i in held)
    check(frozen and lat.count['held_frozen'] == 10, f'hold: b changed while held ({lat.count})')
    print(f'   hold: b unchanged over {lat.count["held_frozen"]} held steps')
    # speed limit: a lower v_max forces the lateral increment to shrink, the progress along stays. Where
    # the reference step alone exceeds v_max, the lateral increment is 0 (the reference is never slowed)
    vm = 0.0012
    rows, move, lat = run_lateral(a, g, [0, -3, 0], v_max=vm)
    excess = max(math.dist(x[2], y[2]) - max(math.dist(x[0], y[0]), vm) for x, y in zip(rows, rows[1:]))
    no_push = all(y[3] == x[3] for x, y in zip(rows, rows[1:]) if math.dist(x[0], y[0]) > vm)
    along_same = all(abs((r[2][0] - r[0][0])) < 1e-12 for r in rows)
    check(lat.count['speed_clips'] > 0 and excess <= 1e-15 and no_push and along_same,
          f'speed: {lat.count}, excess {excess}, no push {no_push}')
    print(f'   speed limit {mm(vm)} mm/step: {lat.count["speed_clips"]} lateral increments shrunk; command step never above '
          f'max(reference step, limit) (excess {excess:.0e} m), b unchanged while the reference step alone exceeds the limit')
    # short moves: the ramp is limited by the decel length and ends at 1
    for L in (0.010, 0.040):
        g2 = [a[0] + L, a[1], a[2]]
        rows, move, lat = run_lateral(a, g2, [0, -3, 0], extra=300)
        check(lat.weight(move) == 1.0 and abs(rows[-1][3] - (-kp * -0.003 / (1 + kp))) < 2e-5,
              f'short {L}: w {lat.weight(move)}, b {mm(rows[-1][3])}')
        print(f'   short move {mm(L)} mm: {move.planned_steps} steps, decel {move.n_dec_used}, ramp {min(20, move.n_dec_used)}, b end {mm(rows[-1][3])} mm')
    # no horizontal basis
    rows, move, lat = run_lateral(a, [a[0] + 5e-5, a[1], a[2] + 0.01], [0, -3, 0])
    check(not lat.enabled and all(r[2] == r[0] for r in rows), 'MIN_XY: feedback should be off')
    print('   no horizontal travel (< MIN_XY): feedback off, command = reference')
    # toy hand: lag plus a held offset; the command still never passes the goal
    for name, a2, g2 in lines[:3]:
        rows, move, lat = run_lateral(a2, g2, [0.0, -3.0, -1.5], toy=True, extra=400, guard=True)
        mon = prof.OvershootMonitor(a2, g2)
        for r in rows:
            mon.update(r[2], r[1])
        s = mon.summary()
        check(s['max_ref_mm'] <= 0, f'toy {name}: command past the goal {s["max_ref_mm"]}')
        print(f'   toy hand {name}: command past goal {s["max_ref_mm"]} mm, b end {mm(rows[-1][3])} mm, '
              f'{move.holds} guard holds, counters {lat.count}')
    # freeze: the next phase keeps the last b
    b = lat.b
    lat.freeze()
    c = lat.apply(rows[-1][0])
    check(lat.frozen and math.dist(c, rows[-1][2]) < 1e-12, 'freeze: the place command jumps')
    print(f'   freeze: first place command = last carry command (b {mm(b)} mm kept)')


def test_state_machine_v72():
    print('9. V7.2 state machine on the stub env, hand sags (0, -3, -1.5) mm while holding the cup (toy, not the robot)')
    try:
        import torch  # noqa: F401
    except ImportError:
        print('   skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0, -0.003, -0.0015)
    for name, blue, pink in (('carry +x 0.2 m', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]),
                             ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
        res = {}
        for lat in (False, True):
            env = StubEnv(blue, pink, [8.99, 6.31, 1.49], held_bias=sag)
            sm = v7.CupStackingStateMachineV7()
            sm.configure(carry_dec=150, lat_fb=lat)
            sm.reset()
            actions = []
            steps = 0
            while not sm.is_episode_done and steps < 4000:
                act = sm.get_action(env)
                actions.append([float(v) for v in act[0][:3]])
                env.step(act)
                sm.after_step(env)
                sm.advance()
                steps += 1
            reasons = sm.finish_checks()
            res[lat] = (sm, actions, reasons, env)
        (s0, a0, r0, e0), (s1, a1, r1, e1) = res[False], res[True]
        check(s0.variant == 'V7.1' and s1.variant == 'V7.2', f'{name}: variants {s0.variant} / {s1.variant}')
        check(all(math.dist(a, x[2:5]) < 1e-5 for a, x in zip(a0, s0.log)), f'{name}: V7.1 sends a command other than the reference')
        check(all(x[8] == 0 and x[2:5] == [round(v, 6) for v in y[:3]] for x, y in zip(s0.lat_log, a0[-len(s0.lat_log):])),
              f'{name}: V7.1 b not zero or command not the reference')
        check(s1.config_summary()['lateral']['enabled'] and not s0.config_summary()['lateral']['enabled'], f'{name}: config')
        carry = [x for x in s1.lat_log if x[1] == 4]
        after = [x for x in s1.lat_log if x[1] > 4]
        check(len({x[8] for x in after}) == 1 and after[0][8] == carry[-1][8] != 0, f'{name}: b not frozen after the carry')
        first_place = next(i for i, x in enumerate(s1.log) if x[1] == 5)
        jump = math.dist(a1[first_place][:2], a1[first_place - 1][:2])
        check(jump < 1e-9, f'{name}: command xy jumps {mm(jump)} mm into the place')
        oc = s1.moves['carry'].get('overshoot_cmd', {})
        check(oc.get('max_cmd_mm') is not None and oc['max_cmd_mm'] <= 0, f'{name}: command past goal {oc}')
        check(not any('command past goal' in r for r in r1), f'{name}: reasons {r1}')
        lat0 = s0.segments['4'].get('lat_max_mm')
        end = lambda sm: [x for x in sm.post_log if x[1] == 4][-1]
        d = s1.moves['carry']['overshoot']['dir']
        endlat = lambda sm: 1000 * ((end(sm)[5] - end(sm)[2]) * -d[1] + (end(sm)[6] - end(sm)[3]) * d[0])
        check(abs(endlat(s1)) < abs(endlat(s0)), f'{name}: end lateral {endlat(s0):.2f} -> {endlat(s1):.2f} mm')
        print(f'   {name}: carry end lateral V7.1 {endlat(s0):+.2f} -> V7.2 {endlat(s1):+.2f} mm, b {s1.lateral["final_b_mm"]} mm '
              f'(limit {s1.lateral["limit_clips"]}, rate {s1.lateral["rate_clips"]}, speed {s1.lateral["speed_clips"]}, '
              f'held {s1.lateral["held_frozen"]}), command past goal {oc["max_cmd_mm"]} mm, place jump {mm(jump)} mm')
        print(f'      steps {len(s0.log)} / {len(s1.log)}, end reasons V7.2 {s1.end_reasons}, carry lateral max V7.1 {lat0}, '
              f'cups after release {s1.lateral.get("cups_xy_release_end_mm")} mm, reject V7.1 {r0} / V7.2 {r1}')
    s1.reset()
    check(s1._lat is None and s1.lat_log == [] and s1.lateral is None and s1.lat_params['enabled'],
          'reset: feedback state not cleared or settings lost')
    print('   reset: feedback state cleared, settings kept')


# ---------------------------------------------------------------- 10-12. V7.3
def test_strict_command():
    print('10. V7.3-A exact command check (StrictCommand)')
    from fractions import Fraction
    f32, n32 = prof.to_f32, prof.next_f32
    g = [prof.to_f32(9.1234567), prof.to_f32(6.4567891), prof.to_f32(1.16)]
    ulp = abs(n32(g[0], 1) - g[0])
    check(n32(n32(g[0], 1), -1) == g[0] and 9e-7 < ulp < 1e-6 and n32(0.0, 1) > 0 > n32(0.0, -1), f'float32 neighbours, ulp {ulp}')
    print(f'   float32 unit in the last place at x = {g[0]:.4f} m: {ulp:.3e} m; float64: {math.ulp(g[0]):.3e} m')
    d = (0.99279, 0.1199)
    # display 0.0000 mm but positive (float64): the exact check must flag it, the rounded value cannot
    sc = prof.StrictCommand(g, d, 'float64', fix=False)
    p = [g[0] + 2 * math.ulp(g[0]), g[1], g[2]]
    _, info = sc.make(g, [p[0] - g[0], 0.0, 0.0])
    why = sc.check_sent(1, 4, info['final'], info, True)
    s = sc.summary()
    check(info['theory'] == 0 and why == 'command past goal' and s['cmd_violated'] and s['max_cmd_m'] > 0
          and round(s['max_cmd_m'] * 1000, 4) == 0.0, f'tiny positive not flagged: {why} {s}')
    print(f'   "0.0000 mm but positive": exact {s["max_cmd_m"]:.3e} m, shown {round(s["max_cmd_m"] * 1000, 4)} mm, flagged {s["cmd_violated"]}')
    for e_set, exp in ((0.0, False), (-1e-15, False)):
        sc = prof.StrictCommand(g, d, 'float64', fix=False)
        q = [g[0] + e_set * d[0], g[1] + e_set * d[1], g[2]]
        _, info = sc.make(q, [0.0, 0.0, 0.0])
        sc.check_sent(1, 4, info['final'], info, True)
        check(sc.violated == exp, f'value {e_set}: flagged {sc.violated}')
    print('   exactly on the goal and 1e-15 m before it: not flagged')
    # random lateral offsets at ~9 m, both precisions, both constructions
    import random
    rng = random.Random(7)
    dirs = [(1.0, 0.0), (-1.0, 0.0), (0.99279, 0.1199), (0.91032, -0.4139), (-0.6, 0.8), (0.0, -1.0)]
    print('   precision  construction  steps  cast past goal  sent past goal  fixed steps  max fix (m)   fails')
    for prec in ('float32', 'float64'):
        rnd = prof.PRECISION[prec][0]
        for fix in (False, True):
            n = cast_pos = sent_pos = 0
            fixed, fmax, fails = 0, 0.0, 0
            for dd in dirs:
                nrm = math.hypot(*dd)
                dd = (dd[0] / nrm, dd[1] / nrm)
                nn = (-dd[1], dd[0])
                gg = [rnd(8.9 + rng.random() * 0.3), rnd(6.2 + rng.random() * 0.3), rnd(1.16)]
                sc = prof.StrictCommand(gg, dd, prec, fix=fix)
                for i in range(400):
                    back = 0.0 if i % 3 == 0 else rng.random() * 2e-6        # reference on or just before the goal
                    ref = [rnd(gg[0] - back * dd[0]), rnd(gg[1] - back * dd[1]), gg[2]]
                    if exact_past(ref, gg, dd):
                        continue                                             # the reference itself must be on or before
                    b = (rng.random() - 0.5) * 4e-3
                    _, info = sc.make(ref, [b * nn[0], b * nn[1], 0.0])
                    sent = [rnd(v) for v in info['final']]
                    why = sc.check_sent(i, 4, sent, info, True)
                    n += 1
                    cast_pos += info['e_cast'] > 0
                    sent_pos += prof.exact_along(sent, gg, dd) > 0
                    fails += why is not None
                s2 = sc.summary()
                fixed += s2['fixed_steps']
                fmax = max(fmax, s2['fix_max_m'])
            if fix:
                check(sent_pos == 0 and fails == 0, f'{prec} fix: {sent_pos} commands past goal, {fails} fails')
                check(fmax <= 4 * (1e-6 if prec == 'float32' else 2e-15), f'{prec} fix: correction {fmax} m')
            else:
                check(fails == sent_pos, f'{prec} V7.2 construction: fails {fails} vs past {sent_pos}')
            print(f'   {prec:<9}  {"fix (V7.3-A)" if fix else "V7.2 r + b n":<12}  {n:5d}  {cast_pos:14d}  {sent_pos:14d}  '
                  f'{fixed:11d}  {fmax:.2e}     {fails}')
    # reference past the goal: fails even with fix (the fix never hides a real overshoot)
    sc = prof.StrictCommand(g, d, 'float32', fix=True)
    ref = [f32(g[0] + 5e-6), g[1], g[2]]
    _, info = sc.make(ref, [0.0, 0.0, 0.0])
    why = sc.check_sent(1, 4, info['final'], info, True)
    check(why == 'reference past goal' and info['fixes'] == 0, f'reference past goal: {why}')
    # an offset with an along part (not representation): too large to explain, not corrected
    sc = prof.StrictCommand(g, d, 'float32', fix=True)
    _, info = sc.make(g, [3e-6 * d[0], 3e-6 * d[1], 0.0])
    why = sc.check_sent(1, 4, info['final'], info, True)
    check(why == 'cast error too large' and info['fixes'] == 0, f'real along offset: {why}')
    # tensor mismatch
    sc = prof.StrictCommand(g, d, 'float32', fix=True)
    _, info = sc.make(g, [0.0, 0.0, 0.0])
    why = sc.check_sent(1, 4, [info['final'][0] - 1e-6, info['final'][1], info['final'][2]], info, True)
    check(why == 'tensor differs from the checked command', f'mismatch: {why}')
    # outside the window: recorded, never a reject reason
    sc = prof.StrictCommand(g, d, 'float64', fix=False)
    _, info = sc.make([g[0] + 1e-6, g[1], g[2]], [0.0, 0.0, 0.0])
    sc.check_sent(1, 5, info['final'], info, False)
    check(not sc.violated and len(sc.rows) == 1, 'outside the window should only be recorded')
    print('   reference past goal -> fail without correction; along offset 3 um -> "cast error too large", not corrected;'
          ' tensor mismatch detected; outside the window only recorded')


def exact_past(p, g, d):
    return prof.exact_along(p, g, d) > 0


def test_progress_limiter():
    print('11. V7.3-B progress limiter (ProgressLimiter; hand models, not the robot)')
    z = 1.16
    cases = [('+x 200 mm', [8.90, 6.45, z], [9.10, 6.45, z]), ('diag 250 mm', [8.90, 6.50, z], [8.90 + 0.25 * 0.91032, 6.50 - 0.25 * 0.4139, z]),
             ('short 10 mm', [8.90, 6.45, z], [8.91, 6.45, z])]
    for name, a, g in cases:
        L = math.dist(a, g)
        d = [(g[0] - a[0]) / L, (g[1] - a[1]) / L]
        # hand 5 mm behind the reference: never triggers, identical to the original stepping
        refs = {}
        for lim in (False, True):
            mv = prof.SCurveMove(a, g, n_dec=150, brake_steps=prof.BRAKE_STEPS,
                                 limiter=prof.ProgressLimiter(a, g) if lim else None)
            hand = hp = None
            out = []
            for _ in range(mv.planned_steps + 30):
                r = mv.step(hand, hp)
                out.append(r)
                hp, hand = hand, [r[0] - 0.005 * d[0], r[1] - 0.005 * d[1], r[2]]
            refs[lim] = (out, mv)
        same = refs[False][0] == refs[True][0]
        check(same and refs[True][1].limiter.count['triggered'] == 0, f'{name}: behind hand changes the reference')
        # stress case, guard OFF (brake_steps=0, not the recorder setting): hand 0.5 mm ahead and following the
        # reference; the multiplier can reach 0 and the reference creeps (handoff 2.4.9)
        mv = prof.SCurveMove(a, g, n_dec=150, brake_steps=0, limiter=prof.ProgressLimiter(a, g))
        hand, hp, out, ss, ms, ev_before = None, None, [], [], [], []
        for i in range(mv.planned_steps + 400):
            s0 = mv.s
            r = mv.step(hand, hp)
            out.append(r)
            ss.append(mv.s)
            ms.append(mv.limiter.m)
            if s0 < mv.dec_start:
                ev_before.append(mv.limiter.count['evaluated'])
            hp, hand = hand, [r[0] + 0.0005 * d[0], r[1] + 0.0005 * d[1], r[2]]
            if mv.done:
                break
        lim = mv.limiter
        mon = prof.OvershootMonitor(a, g)
        for r in out:
            mon.update(r, r)
        steps = [math.dist(x, y) for x, y in zip(out, out[1:])]
        rec = max(y - x for x, y in zip(ms, ms[1:])) if len(ms) > 1 else 0
        check(all(y >= x for x, y in zip(ss, ss[1:])), f'{name}: progress goes back')
        check(mon.summary()['max_ref_m'] <= 0, f'{name}: reference past goal')
        check(max(steps) <= prof.V_PEAK * (1 + 1e-9), f'{name}: step {max(steps)}')
        check(rec <= 1 / lim.recover + 1e-12, f'{name}: multiplier rises {rec} per step')
        check(not ev_before or max(ev_before) == 0, f'{name}: evaluated before the decel')
        check(lim.count['triggered'] > 0 and 0 <= lim.min_m < 1, f'{name}: never limited {lim.summary()}')
        print(f'   {name}, guard off (stress): plan {mv.planned_steps} steps, hand 0.5 mm ahead -> {len(out)} steps (done {mv.done}), '
              f'first trigger at step {lim.first_trigger} (decel from {mv.dec_start + 1}), min m {lim.min_m:.3f}, '
              f'{lim.count["limited"]} limited steps, deficit {lim.deficit:.1f} steps')
    # with the guard ON (recorder setting) the limiter only runs when remaining > BRAKE_STEPS * v, so the
    # multiplier never drops below smoothstep(BRAKE_STEPS / lookahead) = 0.259 (handoff 2.4.9)
    bound = prof.smoothstep(prof.BRAKE_STEPS / prof.ProgressLimiter.LOOKAHEAD)
    for name, kp, kd in (('damped', 0.03, 0.25), ('springy', 0.05, 0.12)):
        for lead in (0.0, 0.0003, 0.00072):
            a, g = cases[0][1], cases[0][2]
            mv = prof.SCurveMove(a, g, n_dec=150, brake_steps=prof.BRAKE_STEPS, limiter=prof.ProgressLimiter(a, g))
            toy, h, hp, mts = ToyHand(a, kp, kd), None, None, []
            for _ in range(mv.planned_steps + 600):
                r = mv.step(h, hp)
                if not mv.last_held and mv.limiter.last and mv.limiter.last[2] is not None and mv.limiter.last[2] > 0 \
                        and mv.limiter.last[1] > 0:
                    mts.append((mv.limiter.last[3], mv.limiter.last[0] / mv.limiter.last[2]))
                p = toy(r)
                hp, h = h, [p[0] + lead, p[1], p[2]]
                if mv.done:
                    break
            lo = min((m for m, _ in mts), default=1.0)
            check(lo >= bound - 1e-12 and all(q > prof.BRAKE_STEPS for _, q in mts) and mv.limiter.min_m >= bound - 1e-12,
                  f'guard on, {name} lead {lead}: multiplier {lo} below {bound}')
            print(f'   guard on, toy {name}, lead {lead * 1000:.2f} mm: limiter ran {len(mts)} steps, min m {mv.limiter.min_m:.3f} '
                  f'(bound {bound:.3f}), {mv.holds} guard holds, reference arrived {mv.done} after {mv.steps_taken} steps')
    # guard first: a held step does not evaluate the limiter and does not advance
    a, g = cases[0][1], cases[0][2]
    mv = prof.SCurveMove(a, g, n_dec=150, brake_steps=prof.BRAKE_STEPS, limiter=prof.ProgressLimiter(a, g))
    for _ in range(mv.dec_start + 5):
        mv.step()
    s0, ev0 = mv.s, mv.limiter.count['evaluated']
    near = [g[0] - 0.0004, g[1], g[2]]
    mv.step(near, [near[0] - 0.0003, near[1], near[2]])
    check(mv.last_held and mv.s == s0 and mv.limiter.count['evaluated'] == ev0, 'guard: held step advanced or evaluated')
    print('   guard first: a held step neither advances nor evaluates the limiter')


def test_state_machine_v73():
    print('12. V7.3 state machine on the stub env, hand sags (0, -3, -1.5) mm while holding (toy, not the robot)')
    try:
        import torch
    except ImportError:
        print('   skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0, -0.003, -0.0015)
    blue, pink = [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]
    runs = {}
    for dt in (torch.float64, torch.float32):
        for mode, prog in (('legacy', False), ('strict', False), ('fix', False), ('fix', True)):
            env = StubEnv(blue, pink, [8.99, 6.31, 1.49], held_bias=sag, dtype=dt)
            sm = v7.CupStackingStateMachineV7()
            sm.configure(carry_dec=150, lat_fb=True, cmd_check=mode, prog_limit=prog)
            sm.reset()
            acts, n = [], 0
            while not sm.is_episode_done and n < 4000:
                a = sm.get_action(env)
                acts.append(a[0, :3].tolist())
                env.step(a)
                sm.after_step(env)
                sm.advance()
                n += 1
            reasons = sm.finish_checks()
            runs[(str(dt)[-7:], mode, prog)] = (sm, acts, reasons)
    for dt in ('float64', 'float32'):
        leg, st_, fx, pb = (runs[(dt, 'legacy', False)], runs[(dt, 'strict', False)], runs[(dt, 'fix', False)],
                            runs[(dt, 'fix', True)])
        check(leg[0].variant == 'V7.2' and st_[0].variant == 'V7.2-strict' and fx[0].variant == 'V7.3-A' and pb[0].variant == 'V7.3-B',
              f'{dt}: variants {leg[0].variant} {st_[0].variant} {fx[0].variant} {pb[0].variant}')
        check(leg[1] == st_[1], f'{dt}: strict changed the commands')
        c = st_[0].cmd_check_summary
        check(c is not None and c['precision'] == dt and c['fix'] is False, f'{dt}: strict summary {c}')
        for name, (sm, acts, reasons) in (('V7.3-A', fx), ('V7.3-B', pb)):
            cs = sm.cmd_check_summary
            rows = sm._strict.rows
            sent_ok = all(r[5] <= 0 for r in rows if r[-1])
            check(cs['precision'] == dt and not cs['cmd_violated'] and sent_ok, f'{dt} {name}: command check {cs}')
            check(not any('command past goal' in r for r in reasons), f'{dt} {name}: reasons {reasons}')
            # independent: the actions actually returned (tensor) in the window, exact projection on the goal
            win = [i for i, x in enumerate(sm.log) if x[1] == 4]
            win.append(win[-1] + 1)
            goal, dd = sm._strict.goal, sm._strict.d
            check(all(prof.exact_along(acts[i], goal, dd) <= 0 for i in win), f'{dt} {name}: an action past the goal')
            check(len(rows) == len([x for x in sm.log if x[1] >= 4]), f'{dt} {name}: cmd_log rows {len(rows)}')
            check(sm.late is not None and 'tilt_deg' in sm.late and 'retreat_finger_to_blue_axis' in sm.late,
                  f'{dt} {name}: phases 6-8 metrics {sm.late}')
        # V7.3-A vs V7.2 legacy in the stub: same motion up to representation (b n added in another order)
        dmax = max(math.dist(x, y) for x, y in zip(leg[1], fx[1])) if len(leg[1]) == len(fx[1]) else None
        pr = pb[0].prog
        print(f'   {dt}: V7.2 strict past-goal steps {c["n_fails"]} (max {c["max_cmd_m"]:.2e} m); V7.3-A fixes '
              f'{fx[0].cmd_check_summary["fixed_steps"]} steps (max {fx[0].cmd_check_summary["fix_max_m"]:.2e} m), '
              f'max command difference to V7.2 {"n/a" if dmax is None else f"{dmax:.2e} m"}; reasons A {fx[2]}')
        print(f'      V7.3-B: limiter {pr}, carry hand past goal A {fx[0].moves["carry"]["overshoot"]["max_hand_mm"]} / '
              f'B {pb[0].moves["carry"]["overshoot"]["max_hand_mm"]} mm, end reasons B {pb[0].end_reasons}')
    sm = runs[('float32', 'fix', True)][0]
    print(f'   phases 6-8 metrics (toy): blue {sm.late["blue"]}, tilt {sm.late["tilt_deg"]}')
    sm.reset()
    check(sm._strict is None and sm.prog_log == [] and sm.late_log == [] and sm.late is None and sm.cmd_check == 'fix'
          and sm.prog_params['enabled'], 'reset: V7.3 state not cleared or settings lost')
    try:
        v7.CupStackingStateMachineV7().configure(prog_limit=True)
        check(False, 'prog_limit without fix accepted')
    except ValueError:
        pass
    print('   reset clears V7.3 state and keeps settings; prog_limit without cmd_check=fix is refused')


# ---------------------------------------------------------------- 13-14. V7.4
def run_along(start, goal, bias_mm, along=True, extra=300, n_dec=150, held=(), v_max=prof.V_PEAK, switch=None,
              toy=False, guard=False, ki=prof.AlongFeedback.KI):
    """Carry with the lateral feedback on and the along feedback on or off. The hand sits at the previous
    command + a fixed offset (switch=(step, new_bias_mm) changes it), or a toy hand following command + offset."""
    move = prof.SCurveMove(start, goal, n_dec=n_dec, brake_steps=prof.BRAKE_STEPS if guard else 0)
    lat = prof.LateralFeedback(start, goal, True, v_max=v_max)
    al = prof.AlongFeedback(lat, along, ki=ki, v_max=v_max)
    B = [v / 1000 for v in bias_mm]
    th = ToyHand([s + b for s, b in zip(start, B)]) if toy else None
    hand, hp, rows = [s + b for s, b in zip(start, B)], None, []
    for i in range(move.planned_steps + extra):
        if switch and i == switch[0]:
            B = [v / 1000 for v in switch[1]]
        r_prev = move.ref()
        ref = move.step(hand if guard else None, hp if guard else None)
        if i in held:
            move.last_held = True
        lat.step(move, ref, hand)
        cmd = al.step(move, r_prev, ref, hand)
        rows.append((ref, hand, cmd, lat.b, al.a, move.s))
        hp = hand
        hand = th([c + b for c, b in zip(cmd, B)]) if toy else [c + b for c, b in zip(cmd, B)]
    return rows, move, lat, al


def test_along():
    from fractions import Fraction
    globals()['Fraction'] = Fraction
    print('13. V7.4 along feedback (pure Python; static-offset hand and toy hand, not the robot)')
    rate, amax = prof.AlongFeedback.RATE, prof.AlongFeedback.A_MAX
    z = 1.16
    lines = [('+x 200 mm', [8.90, 6.45, z], [9.10, 6.45, z]), ('-x 200 mm', [9.10, 6.45, z], [8.90, 6.45, z]),
             ('diag (0.91,-0.41) 250 mm', [8.90, 6.50, z], [8.90 + 0.25 * 0.91032, 6.50 - 0.25 * 0.4139, z]),
             ('diag (-0.6,0.8) 120 mm', [9.05, 6.30, z], [9.05 - 0.072, 6.30 + 0.096, z])]
    print('   case                        lead mm  a end   hand along end  max|da|  max step  past goal  b same  z  a before decel')
    for name, a0, g in lines:
        L = math.dist(a0[:2], g[:2])
        d = [(g[0] - a0[0]) / L, (g[1] - a0[1]) / L]
        n = [-d[1], d[0]]
        for lead in (0.5, 0.72, 1.5, -0.5):
            bias = [1000 * (lead / 1000 * d[0] - 0.003 * n[0]), 1000 * (lead / 1000 * d[1] - 0.003 * n[1]), -5.0]
            rows, move, lat, al = run_along(a0, g, bias)
            ref_only, _, _, _ = run_along(a0, g, bias, along=False)
            a_end = rows[-1][4]
            expect = min(max(lead, 0) / 1000, amax)
            hand_al = (rows[-1][1][0] - g[0]) * d[0] + (rows[-1][1][1] - g[1]) * d[1]
            das = [abs(y[4] - x[4]) for x, y in zip(rows, rows[1:])]
            st_ = max(math.dist(x[2], y[2]) - max(math.dist(x[0], y[0]), prof.V_PEAK) for x, y in zip(rows, rows[1:]))
            past = max(prof.exact_along(r[2], g, d) for r in rows)
            theory = max(prof.exact_along(r[0], g, d) - Fraction(r[4]) for r in rows)   # (r - g).d - a, exact
            inside = min((r[2][0] - a0[0]) * d[0] + (r[2][1] - a0[1]) * d[1] for r in rows)
            bsame = max(abs(x[3] - y[3]) for x, y in zip(rows, ref_only))
            dz = max(abs(r[2][2] - r[0][2]) for r in rows)
            pre = max(r[4] for r in rows if r[5] <= move.dec_start)
            check(abs(a_end - expect) < 2e-6, f'{name} lead {lead}: a {mm(a_end)} mm, expected {mm(expect)}')
            check(0 <= min(r[4] for r in rows) and max(r[4] for r in rows) <= amax + 1e-15, f'{name} lead {lead}: a out of [0, 1 mm]')
            check(max(das) <= rate * (1 + 1e-9), f'{name} lead {lead}: da {mm(max(das))} mm')
            check(st_ <= 1e-15, f'{name} lead {lead}: combined step above the limit by {st_}')
            # theory <= 0 exactly; the float64 command may show a representation error (2 ulp), which the state
            # machine's exact check corrects in the sent path (test 14)
            check(theory <= 0 and past <= 4 * math.ulp(9.2) and inside >= -1e-12,
                  f'{name} lead {lead}: theory {float(theory)} / past goal {float(past)} / before start {inside}')
            check(bsame < 1e-12 and dz == 0 and pre == 0, f'{name} lead {lead}: b differs {bsame} / z {dz} / a before decel {pre}')
            print(f'   {name:<27} {lead:+5.2f}  {mm(a_end):5.3f}  {mm(hand_al):+8.3f}        {mm(max(das)):.3f}    '
                  f'{mm(max(math.dist(x[2], y[2]) for x, y in zip(rows, rows[1:]))):.3f}    {float(past) * 1000:+.4f}   '
                  f'{bsame:.0e}  {dz:.0f}  {mm(pre)}')
    a0, g = lines[0][1], lines[0][2]
    # lead then lag: the pull-back is released and never goes negative
    m0 = prof.SCurveMove(a0, g, n_dec=150)
    rows, move, lat, al = run_along(a0, g, [0.6, -3, 0], switch=(m0.planned_steps + 60, [-0.4, -3, 0]))
    peak = max(r[4] for r in rows)
    check(peak > 0.0005 and rows[-1][4] == 0 and al.count['reversals'] >= 1 and al.count['sat_zero'] > 0,
          f'lead -> lag: peak {mm(peak)}, end {mm(rows[-1][4])}, {al.summary()}')
    print(f'   lead +0.6 then lag -0.4 mm: a rises to {mm(peak)} mm, returns to {mm(rows[-1][4])} mm (held at 0 for '
          f'{al.count["sat_zero"]} steps), {al.count["reversals"]} reversal(s)')
    # hold freeze
    held = set(range(m0.dec_start + 30, m0.dec_start + 40))
    rows, move, lat, al = run_along(a0, g, [0.5, -3, 0], held=held)
    check(all(rows[i][4] == rows[i - 1][4] for i in held) and al.count['held_frozen'] == 10, f'hold: {al.summary()}')
    print(f'   hold: a unchanged over {al.count["held_frozen"]} held steps')
    # combined step limit
    vm = 0.0012
    rows, move, lat, al = run_along(a0, g, [0.5, -3, 0], v_max=vm)
    ex = max(math.dist(x[2], y[2]) - max(math.dist(x[0], y[0]), vm) for x, y in zip(rows, rows[1:]))
    check(ex <= 1e-15 and al.count['speed_clips'] + al.count['infeasible'] > 0, f'speed: excess {ex}, {al.summary()}')
    print(f'   step limit {mm(vm)} mm/step: {al.count["speed_clips"]} along increments limited, {al.count["infeasible"]} infeasible '
          f'(a kept), command step never above max(reference step, limit)')
    # short move with a large lead: the command stays inside the original interval
    g2 = [a0[0] + 0.004, a0[1], a0[2]]
    rows, move, lat, al = run_along(a0, g2, [1.5, -3, 0], n_dec=150)
    inside = min((r[2][0] - a0[0]) for r in rows)
    check(inside >= -1e-12 and al.count['bound_clips'] >= 0, f'short: before start {inside}')
    print(f'   short 4 mm move, lead 1.5 mm: a end {mm(rows[-1][4])} mm, command never before the start ({mm(inside):+.4f} mm)')
    # no basis
    rows, move, lat, al = run_along(a0, [a0[0] + 5e-5, a0[1], a0[2] + 0.01], [0.5, -3, 0])
    check(not al.enabled and all(r[2] == r[0] for r in rows), 'MIN_XY: along feedback should be off')
    print('   no horizontal travel: along feedback off, command = reference')
    # toy hand with the guard: lateral only vs along
    print('   toy hand (second-order, guard 4 steps) + offset (lead, -3 lateral): lateral only vs + along')
    for lead in (0.0, 0.3, 0.72):
        out = {}
        for on in (False, True):
            rows, move, lat, al = run_along(a0, g, [lead, -3, 0], along=on, toy=True, guard=True, extra=600)
            mon = prof.OvershootMonitor(a0, g)
            for r in rows:
                mon.update(r[2], r[1])
            tail = sorted((r[1][0] - g[0]) * 1000 for r in rows[-10:])
            out[on] = (mon.summary()['max_hand_mm'], (tail[4] + tail[5]) / 2, move.holds, move.done, al.summary())
        check(out[True][0] <= out[False][0] + 1e-9 or lead == 0, f'toy lead {lead}: overshoot grows {out}')
        print(f'      lead {lead:.2f}: max past goal {out[False][0]} -> {out[True][0]} mm, end along {out[False][1]:+.3f} -> '
              f'{out[True][1]:+.3f} mm, holds {out[False][2]} -> {out[True][2]}, arrived {out[False][3]} -> {out[True][3]}, '
              f'a {out[True][4]["final_a_mm"]} mm, reversals {out[True][4]["reversals"]}')
    # freeze into the next phase
    rows, move, lat, al = run_along(a0, g, [0.5, -3, 0])
    lat.freeze()
    c = lat.apply(rows[-1][0])
    check(math.dist(c, rows[-1][2]) < 1e-15, 'freeze: the place command jumps')
    print(f'   freeze: first place command = last carry command (a {mm(al.a)} mm, b {mm(lat.b)} mm kept)')


def test_state_machine_v74():
    print('14. V7.4 state machine on the stub env, hand sags (0.4, -3, -1.5) mm while holding (toy, not the robot)')
    try:
        import torch
    except ImportError:
        print('   skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0004, -0.003, -0.0015)
    for dt in (torch.float64, torch.float32):
        for name, blue, pink in (('carry +x', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            res = {}
            for along in (False, True):
                env = StubEnv(blue, pink, [8.99, 6.31, 1.49], held_bias=sag, dtype=dt)
                sm = v7.CupStackingStateMachineV7()
                sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=along)
                sm.reset()
                acts, k = [], 0
                while not sm.is_episode_done and k < 4000:
                    a = sm.get_action(env)
                    acts.append(a[0, :3].tolist())
                    env.step(a)
                    sm.after_step(env)
                    sm.advance()
                    k += 1
                res[along] = (sm, acts, sm.finish_checks())
            (s0, a0_, r0), (s1, a1, r1) = res[False], res[True]
            tag = f'{str(dt)[-7:]} {name}'
            check(s0.variant == 'V7.3-A' and s1.variant == 'V7.4', f'{tag}: variants {s0.variant} / {s1.variant}')
            cs = s1.cmd_check_summary
            check(not cs['cmd_violated'] and not any('command past goal' in r for r in r1), f'{tag}: command check {cs}')
            d = s1._strict.d
            win = [i for i, x in enumerate(s1.log) if x[1] == 4]
            win.append(win[-1] + 1)
            check(all(prof.exact_along(a1[i], s1._strict.goal, d) <= 0 for i in win), f'{tag}: an action past the goal')
            al = s1.along
            after = [x for x in s1.along_log if x[1] > 4]
            first_place = next(i for i, x in enumerate(s1.log) if x[1] == 5)
            jump = math.dist(a1[first_place][:2], a1[first_place - 1][:2])
            end = lambda sm: [x for x in sm.post_log if x[1] == 4][-1]
            dd = s1.moves['carry']['overshoot']['dir']
            endal = lambda sm: 1000 * ((end(sm)[5] - end(sm)[2]) * dd[0] + (end(sm)[6] - end(sm)[3]) * dd[1])
            check(not after and jump < 1e-6 and al['n_step_over'] == 0, f'{tag}: along {al}, place jump {jump}')
            if endal(s0) > 0:          # hand ahead: the pull-back builds up and the lead shrinks
                check(al['final_a_mm'] > 0 and abs(endal(s1)) < abs(endal(s0)), f'{tag}: end along {endal(s0):.3f} -> {endal(s1):.3f}, {al}')
            else:                      # hand behind: no pull-back, the commands are those of V7.3-A
                check(al['final_a_mm'] == 0 and al['first_update'] is None and a1 == a0_, f'{tag}: lagging hand changed the commands {al}')
            print(f'   {tag}: carry end along V7.3-A {endal(s0):+.3f} -> V7.4 {endal(s1):+.3f} mm, a {al["final_a_mm"]} mm '
                  f'(first update {al["first_update"]}, held {al["held_frozen"]}, rate {al["rate_clips"]}, sat {al["sat_max"]}, '
                  f'reversals {al["reversals"]}), hand past goal {s0.moves["carry"]["overshoot"]["max_hand_mm"]} -> '
                  f'{s1.moves["carry"]["overshoot"]["max_hand_mm"]} mm, place jump {jump:.1e} m, fixes {cs["fixed_steps"]}, '
                  f'sent step max {al["max_step_sent_mm"]} mm (over {al["n_step_over"]})')
    s1.reset()
    check(s1._along is None and s1.along_log == [] and s1.along is None and s1.along_params['enabled'], 'reset: V7.4 state')
    for kw in (dict(along_fb=True), dict(along_fb=True, lat_fb=True), dict(along_fb=True, lat_fb=True, cmd_check='strict'),
               dict(along_fb=True, lat_fb=True, cmd_check='fix', prog_limit=True)):
        try:
            v7.CupStackingStateMachineV7().configure(carry_dec=150, **kw)
            check(False, f'accepted {kw}')
        except ValueError:
            pass
    print('   reset clears V7.4 state and keeps settings; along_fb without lateral / fix, or with prog_limit, is refused')


# ---------------------------------------------------------------- 15-16. V7.5-A
def _hold_setup(start, goal, a0=0.0, n_dec=150):
    """A carry moved into its late decel, lateral + along (hold_retreat) feedback, a set to a0."""
    move = prof.SCurveMove(start, goal, n_dec=n_dec, brake_steps=prof.BRAKE_STEPS)
    lat = prof.LateralFeedback(start, goal, True)
    al = prof.AlongFeedback(lat, True, hold_retreat=True)
    for _ in range(move.planned_steps - 15):
        r_prev = move.ref()
        ref = move.step()
        lat.step(move, ref, ref)
        al.step(move, r_prev, ref, ref)
    al.a = a0
    lat.extra = [-a0 * al.d[0], -a0 * al.d[1], 0.0]
    lat.prev_cmd = lat.apply(move.ref())
    return move, lat, al


def _hold_step(move, lat, al, x_mm, v_mm, hand_prev=True):
    """One guard hold: hand x mm from the goal along d, moving v mm/step forward."""
    d, g = al.d, move.goal
    h = [g[0] + x_mm / 1000 * d[0], g[1] + x_mm / 1000 * d[1], g[2]]
    hp = [h[0] - v_mm / 1000 * d[0], h[1] - v_mm / 1000 * d[1], h[2]]
    s0, b0 = move.s, lat.b
    r_prev = move.ref()
    ref = move.step(h, hp)
    lat.step(move, ref, h)
    cmd = al.step(move, r_prev, ref, h, hp if hand_prev else None)
    return move.last_held, move.s == s0, lat.b == b0, cmd


def test_hold_retreat():
    print('15. V7.5-A hold rule (AlongFeedback, hold_retreat=True; pure Python)')
    z = 1.16
    rate, budget, amax = prof.AlongFeedback.RATE, 4 * prof.AlongFeedback.RATE, prof.AlongFeedback.A_MAX
    lines = [('+x 200 mm', [8.90, 6.45, z], [9.10, 6.45, z]), ('-x 200 mm', [9.10, 6.45, z], [8.90, 6.45, z]),
             ('diag (0.91,-0.41) 250 mm', [8.90, 6.50, z], [8.90 + 0.25 * 0.91032, 6.50 - 0.25 * 0.4139, z]),
             ('short 10 mm', [8.90, 6.45, z], [8.91, 6.45, z])]
    for name, a0, g in lines:
        # V7.4 second hold of attempt 2: a_entry 0.064, x -0.21, v 0.06 -> p 0.03 -> a_goal 0.064 + w 0.03
        move, lat, al = _hold_setup(a0, g, 0.000064)
        w = lat.weight(move)
        held, s_same, b_same, _ = _hold_step(move, lat, al, -0.21, 0.06)
        exp = 0.000064 + min(budget, w * 0.00003)
        check(held and s_same and b_same and abs(al.a - exp) < 1e-12, f'{name}: small p, a {al.a} vs {exp}, held {held}')
        for _ in range(26):
            _hold_step(move, lat, al, -0.21, 0.06)
        check(abs(al.a - exp) < 1e-12, f'{name}: p summed over the hold ({al.a} vs {exp})')
        # large predicted pass: rises 0.05 mm per step to a_entry + 0.2 mm and stays for 27 steps
        move, lat, al = _hold_setup(a0, g, 0.000064)
        seq = []
        for _ in range(27):
            held, s_same, b_same, _ = _hold_step(move, lat, al, 0.5, 0.1)
            seq.append((al.a, held, s_same, b_same))
        steps = [y[0] - x[0] for x, y in zip([(0.000064,)] + seq, seq)]
        check(all(h and ss and bs for _, h, ss, bs in seq), f'{name}: a step was not held or moved r / b')
        check(all(-1e-18 <= dd <= rate + 1e-15 for dd in steps) and abs(seq[-1][0] - (0.000064 + budget)) < 1e-12,
              f'{name}: 27-step hold, a {mm(seq[-1][0])} mm, steps {[round(x * 1e3, 3) for x in steps[:6]]}')
        n_ramp = sum(1 for dd in steps if dd > 0)
        # near the 1 mm cap
        move, lat, al = _hold_setup(a0, g, 0.00095)
        for _ in range(6):
            _hold_step(move, lat, al, 0.5, 0.1)
        check(abs(al.a - amax) < 1e-12, f'{name}: cap, a {mm(al.a)}')
        # v <= 0: the guard (same speed) does not hold, so the V7.4 rule applies; a held step without the previous
        # reading (only possible if a caller omits it): frozen like V7.4
        move, lat, al = _hold_setup(a0, g, 0.0003)
        held0, *_ = _hold_step(move, lat, al, 0.5, -0.02)
        a1 = al.a
        held1, *_ = _hold_step(move, lat, al, 0.5, 0.1, hand_prev=False)
        check(not held0 and abs(a1 - 0.00035) < 1e-12 and held1 and al.a == a1 and al.count['hold_no_data'] == 1,
              f'{name}: v<=0 / no h_prev: held {held0} {held1}, a {mm(a1)} -> {mm(al.a)}, {al.count}')
        # leave the hold: V7.4 update from the a in use, no jump; a new hold takes a new a_entry
        move, lat, al = _hold_setup(a0, g, 0.0001)
        for _ in range(4):
            _hold_step(move, lat, al, 0.5, 0.1)
        a_hold = al.a
        r_prev = move.ref()
        hb = [move.goal[0] - 0.003 * al.d[0], move.goal[1] - 0.003 * al.d[1], move.goal[2]]   # far behind: no hold, e < 0
        ref = move.step(hb, hb)
        lat.step(move, ref, hb)
        al.step(move, r_prev, ref, hb, hb)
        check(not move.last_held and abs(al.a - (a_hold - rate)) < 1e-15 and al._a_entry is None,
              f'{name}: release {mm(a_hold)} -> {mm(al.a)}')
        a_e2 = al.a
        _hold_step(move, lat, al, 0.5, 0.1)
        check(al.count['hold_windows'] == 2 and abs(al.windows[-1]['a_entry'] - a_e2) < 1e-18, f'{name}: second window {al.windows}')
        print(f'   {name}: small p -> a {mm(0.000064)} -> {mm(exp)} mm and stays for 27 held steps; large p -> +{n_ramp} steps of '
              f'<= 0.05 mm to {mm(0.000064 + budget)} mm (a_entry + 0.2); cap 1.0 mm; v <= 0 not a hold (V7.4 rule); no h_prev frozen; release '
              f'{mm(a_hold)} -> {mm(a_e2)} mm; second window a_entry {mm(a_e2)} mm')
    # toy hand with the guard (lead along the move): V7.4 vs V7.5-A
    a0, g = lines[0][1], lines[0][2]
    print('   toy hand (springy, guard 4 steps) + lead, -3 mm lateral: V7.4 -> V7.5-A (toy, not the robot)')
    for lead in (0.0, 0.3, 0.72):
        out = {}
        for hr in (False, True):
            move = prof.SCurveMove(a0, g, n_dec=150, brake_steps=prof.BRAKE_STEPS)
            lat = prof.LateralFeedback(a0, g, True)
            al = prof.AlongFeedback(lat, True, hold_retreat=hr)
            toy = ToyHand(a0, 0.05, 0.12)
            h = hp = None
            mon = prof.OvershootMonitor(a0, g)
            tail = []
            for _ in range(move.planned_steps + 500):
                r_prev = move.ref()
                ref = move.step(h, hp)
                lat.step(move, ref, h if h is not None else ref)
                c = al.step(move, r_prev, ref, h if h is not None else ref, hp)
                p_ = toy(c)
                hp, h = h, [p_[0] + lead / 1000, p_[1] - 0.003, p_[2]]
                mon.update(ref, h)
                tail.append((h[0] - g[0]) * 1000)
                if move.done and len(tail) > move.planned_steps + 60:
                    break
            t = sorted(tail[-10:])
            out[hr] = (mon.summary()['max_hand_mm'], (t[4] + t[5]) / 2, move.holds, al.count['reversals'], al.summary())
        hw = out[True][4]                       # toy only: reported, not a pass condition (acceptance is in the sim)
        print(f'      lead {lead:.2f}: max past goal {out[False][0]} -> {out[True][0]} mm, end {out[False][1]:+.3f} -> {out[True][1]:+.3f} mm, '
              f'holds {out[False][2]} -> {out[True][2]}, reversals {out[False][3]} -> {out[True][3]}, hold windows {hw["hold_windows"]}, '
              f'retreat in holds {hw["hold_retreat_total_mm"]} mm')


def test_state_machine_v75():
    print('16. V7.5-A state machine on the stub env, hand sags (0.4, -3, -1.5) mm while holding (toy, not the robot)')
    try:
        import torch
    except ImportError:
        print('   skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0004, -0.003, -0.0015)
    for dt in (torch.float64, torch.float32):
        for name, blue, pink in (('carry +x', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            res = {}
            for hr in (False, True):
                env = StubEnv(blue, pink, [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag, dtype=dt)
                sm = v7.CupStackingStateMachineV7()
                sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, hold_retreat=hr)
                sm.reset()
                acts, k = [], 0
                while not sm.is_episode_done and k < 4000:
                    a = sm.get_action(env)
                    acts.append(a[0, :3].tolist())
                    env.step(a)
                    sm.after_step(env)
                    sm.advance()
                    k += 1
                res[hr] = (sm, acts, sm.finish_checks())
            (s0, a0_, r0), (s1, a1, r1) = res[False], res[True]
            tag = f'{str(dt)[-7:]} {name}'
            check(s0.variant == 'V7.4' and s1.variant == 'V7.5-A', f'{tag}: variants {s0.variant} / {s1.variant}')
            cs = s1.cmd_check_summary
            check(not cs['cmd_violated'] and s1.along['n_step_over'] == 0, f'{tag}: command check {cs} / steps {s1.along}')
            win = [i for i, x in enumerate(s1.log) if x[1] == 4]
            win.append(win[-1] + 1)
            check(all(prof.exact_along(a1[i], s1._strict.goal, s1._strict.d) <= 0 for i in win), f'{tag}: an action past the goal')
            check(all(len(x) == 11 for x in s1.along_log) and all(len(x) == 7 for x in s0.along_log), f'{tag}: along_log columns')
            first_place = next(i for i, x in enumerate(s1.log) if x[1] == 5)
            jump = math.dist(a1[first_place][:2], a1[first_place - 1][:2])
            check(jump < 1e-6, f'{tag}: place jump {jump}')
            al = s1.along
            for wdw in al['windows']:
                check(wdw['retreat_mm'] <= 0.2 + 1e-9 and wdw['a_exit_mm'] <= 1.0 + 1e-9, f'{tag}: window {wdw}')
            print(f'   {tag}: hand past goal V7.4 {s0.moves["carry"]["overshoot"]["max_hand_mm"]} -> V7.5-A '
                  f'{s1.moves["carry"]["overshoot"]["max_hand_mm"]} mm, holds {s0.along["held_frozen"]} -> {al["held_frozen"]}, '
                  f'windows {al["hold_windows"]}, retreat in holds {al["hold_retreat_total_mm"]} mm, a end {al["final_a_mm"]} mm, '
                  f'reversals {s0.along["reversals"]} -> {al["reversals"]}, fixes {cs["fixed_steps"]}')
    s1.reset()
    check(s1._along is None and s1.along_log == [] and s1.hold_retreat, 'reset: V7.5-A state')
    try:
        v7.CupStackingStateMachineV7().configure(carry_dec=150, lat_fb=True, cmd_check='fix', hold_retreat=True)
        check(False, 'hold_retreat without along_fb accepted')
    except ValueError:
        pass
    print('   reset clears the state and keeps the setting; hold_retreat without along_fb is refused')


# ---------------------------------------------------------------- 17. V7.5-B
def test_v75b():
    print('17. V7.5-B: V7.4 with Ki 0.10 (hold freeze kept)')
    z = 1.16
    a0, g = [8.90, 6.45, z], [9.10, 6.45, z]
    for lead in (0.5, 0.72, 1.5, -0.5):
        res = {}
        for ki in (0.20, 0.10):
            rows, move, lat, al = run_along(a0, g, (lead, 0, 0), ki=ki)
            at = next((i for i, r in enumerate(rows) if abs(r[4] - min(max(lead, 0), 1) / 1000) < 1e-6), None)
            res[ki] = (al.a, at, al.count['reversals'])
        check(abs(res[0.10][0] - min(max(lead, 0), 1) / 1000) < 1e-9, f'lead {lead}: Ki 0.10 a {res[0.10][0]}')
        check(lead <= 0 or (res[0.10][1] is not None and res[0.20][1] is not None and res[0.10][1] >= res[0.20][1]),
              f'lead {lead}: Ki 0.10 converges earlier than 0.20 {res}')
        print(f'   lead {lead:+.2f} mm: a -> {mm(res[0.10][0])} mm for both; within 1 um at step {res[0.20][1]} (Ki 0.20) / '
              f'{res[0.10][1]} (Ki 0.10)')
    print('   toy hand (springy, guard 4 steps) + lead, -3 mm lateral: Ki 0.20 -> 0.10 (toy, not the robot)')
    for lead in (0.0, 0.3, 0.72):
        out = {}
        for ki in (0.20, 0.10):
            rows, move, lat, al = run_along(a0, g, (lead, -3, 0), toy=True, guard=True, ki=ki)
            past = [(r[1][0] - g[0]) * 1000 for r in rows]
            k = max(range(len(past)), key=lambda j: past[j])
            t = sorted(past[-10:])
            out[ki] = (max(past), min(past[k:]), (t[4] + t[5]) / 2, move.holds, al.count['reversals'], al.max_a)
        print(f'      lead {lead:.2f}: max past goal {out[0.2][0]:.4f} -> {out[0.1][0]:.4f} mm, lowest after the peak {out[0.2][1]:+.3f} -> '
              f'{out[0.1][1]:+.3f} mm, end {out[0.2][2]:+.3f} -> {out[0.1][2]:+.3f} mm, holds {out[0.2][3]} -> {out[0.1][3]}, '
              f'reversals {out[0.2][4]} -> {out[0.1][4]}, max a {mm(out[0.2][5])} -> {mm(out[0.1][5])} mm')
    try:
        import torch
    except ImportError:
        print('   state machine part skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0004, -0.003, -0.0015)
    for dt in (torch.float64, torch.float32):
        res = {}
        for ki in (0.20, 0.10):
            env = StubEnv([8.90, 6.45, 1.0], [9.10, 6.45, 1.0], [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag, dtype=dt)
            sm = v7.CupStackingStateMachineV7()
            sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=ki)
            sm.reset()
            acts, k = [], 0
            while not sm.is_episode_done and k < 4000:
                a = sm.get_action(env)
                acts.append(a[0, :3].tolist())
                env.step(a)
                sm.after_step(env)
                sm.advance()
                k += 1
            sm.finish_checks()
            res[ki] = sm
        s0, s1 = res[0.20], res[0.10]
        tag = str(dt)[-7:]
        check(s0.variant == 'V7.4' and s1.variant == 'V7.5-B' and s1.config_summary()['along']['ki'] == 0.10,
              f'{tag}: variants {s0.variant} / {s1.variant}')
        check(not s1.cmd_check_summary['cmd_violated'] and s1.along['n_step_over'] == 0, f'{tag}: command check')
        print(f'   {tag} carry +x: hand past goal Ki 0.20 {s0.moves["carry"]["overshoot"]["max_hand_mm"]} -> 0.10 '
              f'{s1.moves["carry"]["overshoot"]["max_hand_mm"]} mm, holds {s0.along["held_frozen"]} -> {s1.along["held_frozen"]}, '
              f'a max {s0.along["max_a_mm"]} -> {s1.along["max_a_mm"]} mm, reversals {s0.along["reversals"]} -> {s1.along["reversals"]}')
    for kw, name, want in ((dict(along_ki=0.10, hold_retreat=True), 'Ki 0.10 + hold rule', 'V7.6'),
                           (dict(along_ki=0.15), 'Ki 0.15', 'custom'), (dict(along_ki=0.15, hold_retreat=True), 'Ki 0.15 + hold', 'custom')):
        sm = v7.CupStackingStateMachineV7()
        sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, **kw)
        check(sm.variant == want, f'{name}: variant {sm.variant}')
    print('   Ki 0.10 + hold rule is V7.6; other Ki values (with or without the hold rule) are custom')


# ---------------------------------------------------------------- 18. V7.6
def test_v76():
    print('18. V7.6: V7.5-B (Ki 0.10) + V7.5-A hold rule')
    z = 1.16
    rate, budget = prof.AlongFeedback.RATE, 4 * prof.AlongFeedback.RATE
    lines = [('+x 200 mm', [8.90, 6.45, z], [9.10, 6.45, z]), ('-x 200 mm', [9.10, 6.45, z], [8.90, 6.45, z]),
             ('diag (0.91,-0.41) 250 mm', [8.90, 6.50, z], [8.90 + 0.25 * 0.91032, 6.50 - 0.25 * 0.4139, z]),
             ('short 10 mm', [8.90, 6.45, z], [8.91, 6.45, z])]
    for name, a0, g in lines:
        res = {}
        for ki in (0.20, 0.10):
            move = prof.SCurveMove(a0, g, n_dec=150, brake_steps=prof.BRAKE_STEPS)
            lat = prof.LateralFeedback(a0, g, True)
            al = prof.AlongFeedback(lat, True, ki=ki, hold_retreat=True)
            for _ in range(move.planned_steps - 15):
                r_prev = move.ref()
                ref = move.step()
                lat.step(move, ref, ref)
                al.step(move, r_prev, ref, ref)
            al.a = 0.000227
            lat.extra = [-al.a * al.d[0], -al.a * al.d[1], 0.0]
            lat.prev_cmd = lat.apply(move.ref())
            seq = []
            for _ in range(27):
                held, s_same, b_same, _ = _hold_step(move, lat, al, 0.5, 0.1)
                seq.append((al.a, held and s_same and b_same))
            a_hold = al.a
            # release: hand 0.2 mm behind the previous reference, no hold -> V7.4 rule at this Ki
            r_prev = move.ref()
            hb = [r_prev[0] - 0.0002 * al.d[0], r_prev[1] - 0.0002 * al.d[1], r_prev[2]]
            ref = move.step(hb, hb)
            lat.step(move, ref, hb)
            al.step(move, r_prev, ref, hb, hb)
            w = lat.weight(move)
            res[ki] = (seq, a_hold, al.a, w, al)
        for ki, (seq, a_hold, a_rel, w, al) in res.items():
            check(all(ok for _, ok in seq) and abs(a_hold - (0.000227 + budget)) < 1e-12, f'{name} Ki {ki}: hold cap {mm(a_hold)}')
            exp = a_hold - min(rate, ki * w * 0.0002)
            check(not al.last[4] or 'held' not in al.last[4], f'{name} Ki {ki}: release step still held')
            check(abs(a_rel - exp) < 1e-9, f'{name} Ki {ki}: release {mm(a_hold)} -> {mm(a_rel)} vs {mm(exp)}')
        check([x for x, _ in res[0.20][0]] == [x for x, _ in res[0.10][0]], f'{name}: the hold rule depends on Ki')
        print(f'   {name}: 27-step hold from 0.227 mm -> {mm(res[0.10][1])} mm for both Ki (same steps); release 0.2 mm behind: '
              f'Ki 0.20 -> {mm(res[0.20][2])} mm, Ki 0.10 -> {mm(res[0.10][2])} mm')
    a0, g = lines[0][1], lines[0][2]
    print('   toy hand (springy, guard 4 steps) + lead, -3 mm lateral: V7.5-B / V7.5-A / V7.6 (toy, not the robot)')
    for lead in (0.0, 0.3, 0.72):
        out = {}
        for tag, ki, hr in (('B', 0.10, False), ('A', 0.20, True), ('V7.6', 0.10, True)):
            move = prof.SCurveMove(a0, g, n_dec=150, brake_steps=prof.BRAKE_STEPS)
            lat = prof.LateralFeedback(a0, g, True)
            al = prof.AlongFeedback(lat, True, ki=ki, hold_retreat=hr)
            toy = ToyHand(a0, 0.05, 0.12)
            h = hp = None
            past = []
            for _ in range(move.planned_steps + 500):
                r_prev = move.ref()
                ref = move.step(h, hp)
                lat.step(move, ref, h if h is not None else ref)
                c = al.step(move, r_prev, ref, h if h is not None else ref, hp)
                p_ = toy(c)
                hp, h = h, [p_[0] + lead / 1000, p_[1] - 0.003, p_[2]]
                past.append((h[0] - g[0]) * 1000)
                if move.done and len(past) > move.planned_steps + 60:
                    break
            k = max(range(len(past)), key=lambda j: past[j])
            t = sorted(past[-10:])
            out[tag] = (max(past), min(past[k:]), (t[4] + t[5]) / 2, al.count['reversals'])
        print('      lead %.2f: ' % lead + ', '.join(f'{t} max {v[0]:.4f} lowest after {v[1]:+.3f} end {v[2]:+.3f} rev {v[3]}' for t, v in out.items()))
    try:
        import torch
    except ImportError:
        print('   state machine part skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0004, -0.003, -0.0015)
    for dt in (torch.float64, torch.float32):
        for name, blue, pink in (('carry +x', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            res = {}
            for hr in (False, True):
                env = StubEnv(blue, pink, [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag, dtype=dt)
                sm = v7.CupStackingStateMachineV7()
                sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=hr)
                sm.reset()
                acts, k = [], 0
                while not sm.is_episode_done and k < 4000:
                    a = sm.get_action(env)
                    acts.append(a[0, :3].tolist())
                    env.step(a)
                    sm.after_step(env)
                    sm.advance()
                    k += 1
                sm.finish_checks()
                res[hr] = (sm, acts)
            (s0, a0_), (s1, a1) = res[False], res[True]
            tag = f'{str(dt)[-7:]} {name}'
            check(s0.variant == 'V7.5-B' and s1.variant == 'V7.6', f'{tag}: variants {s0.variant} / {s1.variant}')
            first = next((x[0] for x in s1.along_log if 'hold_retreat' in x[6]), None)
            idx = next((i for i, x in enumerate(s1.log) if first is not None and x[0] == first), len(a1))
            check(a0_[:idx] == a1[:idx], f'{tag}: commands differ from V7.5-B before the first hold-rule step')
            check(first is None or a0_[idx] != a1[idx], f'{tag}: the first hold-rule step did not change the command')
            cs = s1.cmd_check_summary
            check(not cs['cmd_violated'] and s1.along['n_step_over'] == 0 and s1.along['infeasible'] == 0, f'{tag}: command check')
            win = [i for i, x in enumerate(s1.log) if x[1] == 4]
            win.append(win[-1] + 1)
            check(all(prof.exact_along(a1[i], s1._strict.goal, s1._strict.d) <= 0 for i in win), f'{tag}: an action past the goal')
            for wdw in s1.along['windows']:
                check(wdw['retreat_mm'] <= 0.2 + 1e-9 and wdw['a_exit_mm'] <= 1.0 + 1e-9, f'{tag}: window {wdw}')
            fp = next(i for i, x in enumerate(s1.log) if x[1] == 5)
            check(math.dist(a1[fp][:2], a1[fp - 1][:2]) < 1e-6, f'{tag}: place jump')
            print(f'   {tag}: same commands as V7.5-B for {idx} steps (first hold-rule step at total {first}); hand past goal '
                  f'V7.5-B {s0.moves["carry"]["overshoot"]["max_hand_mm"]} -> V7.6 {s1.moves["carry"]["overshoot"]["max_hand_mm"]} mm, '
                  f'windows {s1.along.get("hold_windows")}, retreat in holds {s1.along.get("hold_retreat_total_mm")} mm, reversals '
                  f'{s0.along["reversals"]} -> {s1.along["reversals"]}, fixes {cs["fixed_steps"]}')
    s1.reset()
    check(s1._along is None and s1.along_log == [] and s1.hold_retreat and s1.along_params['ki'] == 0.10, 'reset: V7.6 state')
    print('   reset clears the state and keeps the setting')


# ---------------------------------------------------------------- 19. V7.7-A
def _damp_run(a0, g, es, held, damp=True, a_init=0.0003, pre=80, e_prev_none_at=None, aw=False, tail=False):
    """Carry in its decel (guard off, holds forced), hand = previous reference + e (mm) along d each step."""
    move = prof.SCurveMove(a0, g, n_dec=150, brake_steps=0)
    lat = prof.LateralFeedback(a0, g, True)
    al = prof.AlongFeedback(lat, True, ki=0.10, hold_retreat=True, damp=damp, anti_windup=aw, tail=tail)
    for _ in range(max(1, move.planned_steps - pre)):
        r_prev = move.ref()
        ref = move.step()
        lat.step(move, ref, ref)
        al.step(move, r_prev, ref, ref)
    d = al.d
    al.a = a_init
    lat.extra = [-a_init * d[0], -a_init * d[1], 0.0]
    lat.prev_cmd = lat.apply(move.ref())
    rows, hp = [], None
    for k, (e_mm, h) in enumerate(zip(es, held)):
        r_prev = move.ref()
        ref = move.step()
        move.last_held = bool(h)
        hand = [r_prev[0] + e_mm / 1000 * d[0], r_prev[1] + e_mm / 1000 * d[1], r_prev[2]]
        lat.step(move, ref, hand)
        if e_prev_none_at == k:
            al._e_prev = None
        a_prev, i_prev = al.a, al.I
        cmd = al.step(move, r_prev, ref, hand, hp)
        rows.append(dict(a_prev=a_prev, i_prev=i_prev, a=al.a, I=al.I, D=al.D, e=al.last[0], w=al.last[1], fl=al.last[4],
                         ld=al.last_damp, law=al.last_aw, lt=al.last_tail, R=max(0, move.planned_steps - move.k), cmd=cmd))
        hp = hand
    return rows, al


def test_v77a():
    print('19. V7.7-A: along speed damping after the first hold (pure Python, then the stub env)')
    z = 1.16
    rate, kv, dlim, ki = prof.AlongFeedback.RATE, prof.AlongFeedback.KV, prof.AlongFeedback.D_LIM, 0.10
    lines = [('+x 200 mm', [8.90, 6.45, z], [9.10, 6.45, z], 80), ('-x 200 mm', [9.10, 6.45, z], [8.90, 6.45, z], 80),
             ('diag (0.91,-0.41) 250 mm', [8.90, 6.50, z], [8.90 + 0.25 * 0.91032, 6.50 - 0.25 * 0.4139, z], 80),
             ('short 10 mm', [8.90, 6.45, z], [8.91, 6.45, z], 20)]
    # e (mm) per step: 5 lead steps, 4 held, then a fast-shrinking lead, a constant speed difference, a constant lead,
    # a lag, a second hold, release
    es = [0.2] * 5 + [0.6, 0.8, 1.0, 1.2] + [1.6, 1.4, 1.2, 1.0, 0.8] + [0.2 + 0.05 * k for k in range(8)] + [0.3] * 6 \
         + [-0.4] * 8 + [0.5] * 3 + [0.1] * 4
    held = [0] * 5 + [1] * 4 + [0] * 5 + [0] * 8 + [0] * 6 + [0] * 8 + [1] * 3 + [0] * 4
    # indices: held 5-8, release 9 (lead jumps 1.2 -> 1.6), shrinking 10-13, constant +0.05 mm/step 15-21 (settled
    # from 17: the 0.05 mm/step bound first), e = 0.3 from 22, lag 28-35, second hold 36-38, release 39
    rel1, seg_u, seg_0, rel2 = 9, (17, 22), (23, 28), 39
    for name, a0, g, pre in lines:
        r1, al1 = _damp_run(a0, g, es, held, True, pre=pre)
        r0, al0 = _damp_run(a0, g, es, held, False, pre=pre)
        check([x['cmd'] for x in r1[:rel1]] == [x['cmd'] for x in r0[:rel1]], f'{name}: differs from V7.6 before the release')
        check(r1[rel1 - 1]['ld'] is None and r1[rel1]['ld'] is not None and al1.first_damp is not None, f'{name}: damping start')
        bad = []
        for k in range(rel1, len(es)):
            x = r1[k]
            if 'held' in x['fl']:
                continue
            if abs(x['a'] - (x['I'] + x['D'])) > 1e-15 or abs(x['a'] - x['a_prev']) > rate + 1e-15 or abs(x['D']) > dlim + 1e-15 \
                    or not (0 <= x['I'] <= prof.AlongFeedback.A_MAX) or x['a'] < -1e-15:
                bad.append((k, 'invariant', x['a'], x['I'], x['D']))
            u = x['ld'][0]
            dreq = min(max(kv * x['w'] * u, -dlim), dlim)
            di = min(max(ki * x['w'] * x['e'], -rate), rate)
            i_base = r1[k - 1]['a'] if 'held' in r1[k - 1]['fl'] else x['i_prev']   # leaving a hold: I = a, D = 0
            if 'damp_clip' not in x['fl'] and (abs(x['D'] - dreq) > 1e-15 or abs(x['I'] - (i_base + di)) > 1e-15):
                bad.append((k, 'exact', x['D'], dreq, x['I'], i_base + di))
        check(not bad, f'{name}: {bad[:3]}')
        Ds = [r1[k]['D'] for k in range(*seg_u)]
        w_ = r1[seg_u[0]]['w']
        check(max(Ds) - min(Ds) < 1e-12 and abs(Ds[0] - min(kv * w_ * 0.00005, dlim)) < 1e-12 and Ds[0] > 0,
              f'{name}: constant speed difference D {[mm(v) for v in Ds]}')
        D0 = [r1[k]['D'] for k in range(seg_u[1] + 1, seg_0[1])]
        check(all(abs(v) < 1e-15 for v in D0), f'{name}: u = 0 but D {D0}')
        # D is projected first from I_prev into a_prev +- 0.05, so it moves at most 0.05 mm per step
        check(r1[rel1]['D'] > 0 and r1[rel1 + 1]['D'] < r1[rel1]['D'] and all(r1[k]['D'] < 0 for k in range(rel1 + 2, rel1 + 5))
              and all(abs(r1[k]['a'] - r1[k]['a_prev']) <= 1e-15 for k in (rel1 + 1, rel1 + 2)),
              f'{name}: sign: growing lead D {r1[rel1]["D"]}, shrinking {[r1[k]["D"] for k in range(rel1 + 1, rel1 + 5)]}')
        lag = [r1[k] for k in range(28, 36)]
        check(all(x['I'] <= x['i_prev'] + 1e-15 for x in lag), f'{name}: lag but I grows')
        w2 = al1.windows[-1]
        check(len(al1.windows) == 2 and abs(w2['a_entry'] - r1[35]['a']) < 1e-18 and abs(r1[35]['a'] - r1[35]['I'] - r1[35]['D']) < 1e-15,
              f'{name}: second hold a_entry {w2}')
        x = r1[rel2]
        check(abs(x['I'] + x['D'] - x['a']) < 1e-15, f'{name}: second release')
        r2, al2 = _damp_run(a0, g, es, held, True, pre=pre, e_prev_none_at=rel1 + 2)
        check(r2[rel1 + 2]['D'] == 0.0 and al2.count['damp_no_data'] == 1, f'{name}: missing history D {r2[rel1 + 2]["D"]}')
        print(f'   {name}: same as V7.6 for {rel1} steps; release (lead +0.4 mm/step): D {mm(r1[rel1]["D"])} mm, then lead shrinking '
              f'0.2 mm/step: D {mm(r1[rel1 + 1]["D"])} -> {mm(r1[rel1 + 2]["D"])} -> {mm(r1[rel1 + 3]["D"])} mm (a held while the '
              f'integral still asks +0.05); '
              f'constant +0.05 mm/step difference -> D {mm(Ds[0])} mm on {len(Ds)} steps (no build-up), u = 0 -> D 0, lag -> I falls, '
              f'second hold a_entry = I + D, missing history -> D 0; max |D| {mm(al1.max_abs_d)} mm, clips {al1.count["damp_clips"]}, '
              f'infeasible {al1.count["damp_infeasible"]}')
    # toy hand with the guard: V7.6 vs V7.7-A
    a0, g = lines[0][1], lines[0][2]
    print('   toy hand (springy, guard 4 steps) + lead, -3 mm lateral: V7.6 -> V7.7-A (toy, not the robot)')
    for lead in (0.0, 0.3, 0.72):
        out = {}
        for dm in (False, True):
            move = prof.SCurveMove(a0, g, n_dec=150, brake_steps=prof.BRAKE_STEPS)
            lat = prof.LateralFeedback(a0, g, True)
            al = prof.AlongFeedback(lat, True, ki=0.10, hold_retreat=True, damp=dm)
            toy = ToyHand(a0, 0.05, 0.12)
            h = hp = None
            past = []
            for _ in range(move.planned_steps + 500):
                r_prev = move.ref()
                ref = move.step(h, hp)
                lat.step(move, ref, h if h is not None else ref)
                c = al.step(move, r_prev, ref, h if h is not None else ref, hp)
                p_ = toy(c)
                hp, h = h, [p_[0] + lead / 1000, p_[1] - 0.003, p_[2]]
                past.append((h[0] - g[0]) * 1000)
                if move.done and len(past) > move.planned_steps + 60:
                    break
            k = max(range(len(past)), key=lambda j: past[j])
            t = sorted(past[-10:])
            out[dm] = (max(past), min(past[k:]), (t[4] + t[5]) / 2, t[-1] - t[0], al.count['reversals'], al.first_damp)
        print(f'      lead {lead:.2f}: max {out[False][0]:.4f} -> {out[True][0]:.4f}, lowest after peak {out[False][1]:+.3f} -> {out[True][1]:+.3f}, '
              f'end median {out[False][2]:+.3f} -> {out[True][2]:+.3f}, range {out[False][3]:.3f} -> {out[True][3]:.3f}, reversals '
              f'{out[False][4]} -> {out[True][4]}, first damped step {out[True][5]}')
    try:
        import torch
    except ImportError:
        print('   state machine part skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0004, -0.003, -0.0015)
    for dt in (torch.float64, torch.float32):
        for name, blue, pink in (('carry +x', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            res = {}
            for dm in (False, True):
                env = StubEnv(blue, pink, [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag, dtype=dt)
                sm = v7.CupStackingStateMachineV7()
                sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True, along_damp=dm)
                sm.reset()
                acts, k = [], 0
                while not sm.is_episode_done and k < 4000:
                    a = sm.get_action(env)
                    acts.append(a[0, :3].tolist())
                    env.step(a)
                    sm.after_step(env)
                    sm.advance()
                    k += 1
                sm.finish_checks()
                res[dm] = (sm, acts)
            (s0, a0_), (s1, a1) = res[False], res[True]
            tag = f'{str(dt)[-7:]} {name}'
            check(s0.variant == 'V7.6' and s1.variant == 'V7.7-A', f'{tag}: variants {s0.variant} / {s1.variant}')
            first = next((x[0] for x in s1.along_log if x[11] is not None), None)
            idx = next((i for i, x in enumerate(s1.log) if first is not None and x[0] == first), len(a1))
            check(a0_[:idx] == a1[:idx], f'{tag}: commands differ from V7.6 before the first damped step')
            check(all(len(x) == 17 for x in s1.along_log), f'{tag}: along_log columns')
            cs = s1.cmd_check_summary
            check(not cs['cmd_violated'] and s1.along['n_step_over'] == 0 and s1.along['infeasible'] == 0, f'{tag}: command check {s1.along}')
            win = [i for i, x in enumerate(s1.log) if x[1] == 4]
            win.append(win[-1] + 1)
            check(all(prof.exact_along(a1[i], s1._strict.goal, s1._strict.d) <= 0 for i in win), f'{tag}: an action past the goal')
            fp = next(i for i, x in enumerate(s1.log) if x[1] == 5)
            check(math.dist(a1[fp][:2], a1[fp - 1][:2]) < 1e-6, f'{tag}: place jump')
            al = s1.along
            print(f'   {tag}: same commands as V7.6 for {idx} steps (first damped step at total {first}); hand past goal '
                  f'{s0.moves["carry"]["overshoot"]["max_hand_mm"]} -> {s1.moves["carry"]["overshoot"]["max_hand_mm"]} mm, damped steps '
                  f'{al.get("damp_steps")}, max |D| {al.get("max_abs_d_mm")} mm, at limit {al.get("damp_at_limit")}, reversals '
                  f'{s0.along["reversals"]} -> {al["reversals"]}, fixes {cs["fixed_steps"]}')
    s1.reset()
    check(s1._along is None and s1.along_log == [] and s1.damp_params['enabled'], 'reset: V7.7-A state')
    for kw, want in ((dict(along_ki=0.20, hold_retreat=True, along_damp=True), 'custom'),
                     (dict(along_ki=0.10, hold_retreat=True, along_damp=True, along_kv=0.3), 'custom')):
        sm = v7.CupStackingStateMachineV7()
        sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, **kw)
        check(sm.variant == want, f'{kw}: variant {sm.variant}')
    try:
        v7.CupStackingStateMachineV7().configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_damp=True)
        check(False, 'along_damp without along_fb accepted')
    except ValueError:
        pass
    print('   reset clears the state; damping on other bases or gains is custom; damping without along_fb is refused')


# ---------------------------------------------------------------- 20. V7.7-B
def test_v77b():
    print('20. V7.7-B: integral anti-windup after the first hold (on V7.7-A; pure Python, then the stub env)')
    z = 1.16
    rate, kv, dlim, ki = prof.AlongFeedback.RATE, prof.AlongFeedback.KV, prof.AlongFeedback.D_LIM, 0.10
    lines = [('+x 200 mm', [8.90, 6.45, z], [9.10, 6.45, z], 80), ('-x 200 mm', [9.10, 6.45, z], [8.90, 6.45, z], 80),
             ('diag (0.91,-0.41) 250 mm', [8.90, 6.50, z], [8.90 + 0.25 * 0.91032, 6.50 - 0.25 * 0.4139, z], 80),
             ('short 10 mm', [8.90, 6.45, z], [8.91, 6.45, z], 20)]
    # held 5-8, release 9, shrinking lead 10-13 (u -0.2), the 2.4.21 example 15-16 (1.185 -> 1.028), growing lead,
    # constant lead, lag, second hold, release
    es = [0.2] * 5 + [0.6, 0.8, 1.0, 1.2] + [1.6, 1.4, 1.2, 1.0, 0.8, 1.185, 1.185, 1.028] + [0.3 + 0.05 * k for k in range(5)] \
         + [0.3] * 4 + [-0.4] * 6 + [0.5] * 3 + [0.1] * 4
    held = [0] * 5 + [1] * 4 + [0] * 8 + [0] * 5 + [0] * 4 + [0] * 6 + [1] * 3 + [0] * 4
    rel1 = 9
    for name, a0, g, pre in lines:
        for damp in (True, False):
            rb, alb = _damp_run(a0, g, es, held, damp, pre=pre, aw=True)
            ra, ala = _damp_run(a0, g, es, held, damp, pre=pre, aw=False)
            base = 'V7.7-A' if damp else 'V7.6'
            check([x['cmd'] for x in rb[:rel1]] == [x['cmd'] for x in ra[:rel1]], f'{name} on {base}: differs before the release')
            check(all(x['law'] is None for x in rb[:rel1]) and rb[rel1]['law'] is not None, f'{name} on {base}: rule start')
            bad = []
            for k in range(rel1, len(es)):
                x = rb[k]
                if 'held' in x['fl']:
                    continue
                e, u, ei = x['law']
                want = max(0.0, e + 4 * u) if (e > 0 and u is not None and u < 0) else e
                if abs(ei - want) > 1e-15:
                    bad.append((k, 'e_I', ei, want))
                di = min(max(ki * x['w'] * ei, -rate), rate)
                if damp:
                    if abs(x['a'] - (x['I'] + x['D'])) > 1e-15 or abs(x['a'] - x['a_prev']) > rate + 1e-15:
                        bad.append((k, 'invariant'))
                    dreq = min(max(kv * x['w'] * x['ld'][0], -dlim), dlim)
                    i_base = rb[k - 1]['a'] if 'held' in rb[k - 1]['fl'] else x['i_prev']
                    if 'damp_clip' not in x['fl'] and (abs(x['D'] - dreq) > 1e-15 or abs(x['I'] - (i_base + di)) > 1e-15):
                        bad.append((k, 'exact', x['I'], i_base + di))
                elif 'bound' not in x['fl'] and abs(x['a'] - min(max(x['a_prev'] + di, 0.0), prof.AlongFeedback.A_MAX)) > 1e-15:
                    bad.append((k, 'exact a', x['a'], x['a_prev'] + di))
            check(not bad, f'{name} on {base}: {bad[:3]}')
            cut = [rb[k]['law'][2] * 1000 for k in range(rel1 + 1, rel1 + 5)]
            check(all(abs(c - w_) < 1e-9 for c, w_ in zip(cut, (0.6, 0.4, 0.2, 0.0))), f'{name} on {base}: shrinking lead e_I {cut}')
            ex = rb[16]
            check(abs(ex['law'][0] * 1000 - 1.028) < 1e-9 and abs(ex['law'][1] * 1000 + 0.157) < 1e-9
                  and abs(ki * ex['w'] * ex['law'][2] * 1000 - 0.1 * ex['w'] * 0.4) < 1e-9, f'{name} on {base}: example {ex["law"]}')
            grow = [rb[k]['law'] for k in range(18, 22)]
            check(all(l_[2] == l_[0] for l_ in grow), f'{name} on {base}: growing lead changed')
            lag = [rb[k]['law'] for k in range(26, 32)]
            check(all(l_[2] == l_[0] for l_ in lag), f'{name} on {base}: lag changed')
            if damp and name == lines[0][0]:
                print(f'   {name} on {base}: same as {base} for {rel1} steps; shrinking lead 1.4/1.2/1.0/0.8 mm at -0.2 mm/step -> e_I 0.6/0.4/0.2/0 mm; '
                      f'2.4.21 example e 1.028, u -0.157 -> e_I 0.400 mm, dI = {ki * ex["w"] * 0.4:.3f} mm (w {ex["w"]:.3f}); '
                      f'growing lead and lag unchanged; a max {mm(max(x["a"] for x in ra))} -> {mm(max(x["a"] for x in rb))} mm')
        print(f'   {name}: exact e_I and I / a updates on V7.7-A and on V7.6 (no damping)')
    a0, g = lines[0][1], lines[0][2]
    print('   toy hand (springy, guard 4 steps) + lead, -3 mm lateral: V7.7-A -> V7.7-B (toy, not the robot)')
    for lead in (0.0, 0.3, 0.72):
        out = {}
        for aw in (False, True):
            move = prof.SCurveMove(a0, g, n_dec=150, brake_steps=prof.BRAKE_STEPS)
            lat = prof.LateralFeedback(a0, g, True)
            al = prof.AlongFeedback(lat, True, ki=0.10, hold_retreat=True, damp=True, anti_windup=aw)
            toy = ToyHand(a0, 0.05, 0.12)
            h = hp = None
            past = []
            for _ in range(move.planned_steps + 500):
                r_prev = move.ref()
                ref = move.step(h, hp)
                lat.step(move, ref, h if h is not None else ref)
                c = al.step(move, r_prev, ref, h if h is not None else ref, hp)
                p_ = toy(c)
                hp, h = h, [p_[0] + lead / 1000, p_[1] - 0.003, p_[2]]
                past.append((h[0] - g[0]) * 1000)
                if move.done and len(past) > move.planned_steps + 60:
                    break
            k = max(range(len(past)), key=lambda j: past[j])
            t = sorted(past[-10:])
            out[aw] = (max(past), min(past[k:]), (t[4] + t[5]) / 2, t[-1] - t[0], al.count['reversals'], al.max_a)
        print(f'      lead {lead:.2f}: max {out[False][0]:.4f} -> {out[True][0]:.4f}, lowest after peak {out[False][1]:+.3f} -> {out[True][1]:+.3f}, '
              f'end median {out[False][2]:+.3f} -> {out[True][2]:+.3f}, reversals {out[False][4]} -> {out[True][4]}, max a '
              f'{mm(out[False][5])} -> {mm(out[True][5])} mm')
    try:
        import torch
    except ImportError:
        print('   state machine part skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0004, -0.003, -0.0015)
    for dt in (torch.float64, torch.float32):
        for name, blue, pink in (('carry +x', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            res = {}
            for aw in (False, True):
                env = StubEnv(blue, pink, [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag, dtype=dt)
                sm = v7.CupStackingStateMachineV7()
                sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                             along_damp=True, along_aw=aw)
                sm.reset()
                acts, k = [], 0
                while not sm.is_episode_done and k < 4000:
                    a = sm.get_action(env)
                    acts.append(a[0, :3].tolist())
                    env.step(a)
                    sm.after_step(env)
                    sm.advance()
                    k += 1
                sm.finish_checks()
                res[aw] = (sm, acts)
            (s0, a0_), (s1, a1) = res[False], res[True]
            tag = f'{str(dt)[-7:]} {name}'
            check(s0.variant == 'V7.7-A' and s1.variant == 'V7.7-B', f'{tag}: variants {s0.variant} / {s1.variant}')
            first = next((x[0] for x in s1.along_log if 'aw' in x[6]), None)
            idx = next((i for i, x in enumerate(s1.log) if first is not None and x[0] == first), len(a1))
            check(a0_[:idx] == a1[:idx], f'{tag}: commands differ from V7.7-A before the first anti-windup step')
            check(all(len(x) == 20 for x in s1.along_log), f'{tag}: along_log columns')
            cs = s1.cmd_check_summary
            check(not cs['cmd_violated'] and s1.along['n_step_over'] == 0 and s1.along['infeasible'] == 0, f'{tag}: command check')
            win = [i for i, x in enumerate(s1.log) if x[1] == 4]
            win.append(win[-1] + 1)
            check(all(prof.exact_along(a1[i], s1._strict.goal, s1._strict.d) <= 0 for i in win), f'{tag}: an action past the goal')
            fp = next(i for i, x in enumerate(s1.log) if x[1] == 5)
            check(math.dist(a1[fp][:2], a1[fp - 1][:2]) < 1e-6, f'{tag}: place jump')
            al = s1.along
            print(f'   {tag}: same commands as V7.7-A for {idx} steps (first cut at total {first}); hand past goal '
                  f'{s0.moves["carry"]["overshoot"]["max_hand_mm"]} -> {s1.moves["carry"]["overshoot"]["max_hand_mm"]} mm, rule steps '
                  f'{al.get("aw_steps")}, cut {al.get("aw_cut")}, to 0 {al.get("aw_zero")}, a max {s0.along["max_a_mm"]} -> {al["max_a_mm"]} mm, '
                  f'reversals {s0.along["reversals"]} -> {al["reversals"]}')
    s1.reset()
    check(s1._along is None and s1.along_log == [] and s1.along_aw, 'reset: V7.7-B state')
    for kw, want in ((dict(along_ki=0.10, hold_retreat=True, along_aw=True), 'custom'),
                     (dict(along_ki=0.20, hold_retreat=True, along_damp=True, along_aw=True), 'custom')):
        sm = v7.CupStackingStateMachineV7()
        sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, **kw)
        check(sm.variant == want, f'{kw}: variant {sm.variant}')
    try:
        v7.CupStackingStateMachineV7().configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_aw=True)
        check(False, 'along_aw without along_fb accepted')
    except ValueError:
        pass
    print('   reset clears the state; anti-windup without damping (V7.6 base) or on other bases is custom; without along_fb refused')


# ---------------------------------------------------------------- 21. V7.7-C
class _Mv:
    def __init__(self, start, goal):
        self.start, self.goal, self.last_held, self.holds, self.goal_updates = start, goal, False, 0, []


def _settle_sm(v7, torch, mode, start, goal):
    sm = v7.CupStackingStateMachineV7()
    sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                 along_damp=True, along_aw=True, settle_mode=mode)
    sm.reset()
    sm._move = _Mv(start, goal)
    sm._goal_w = torch.tensor([goal], dtype=torch.float64)
    sm._reached = 0
    sm._event = 4
    sm.moves['carry'] = {}
    return sm


def _feed(sm, torch, seq, start_x=0.5):
    """seq of (dx_m along +x from the previous reading, da_m, held); readings at y = goal y, z = goal z."""
    out, x = [], start_x
    g = sm._move.goal
    sm._prev_ee = None
    for k, (dx, da, held) in enumerate(seq):
        x_new = x + dx
        ee = torch.tensor([[x_new, g[1], g[2]]], dtype=torch.float64)
        sm._move.last_held = held
        moved = None if sm._prev_ee is None else float(torch.linalg.norm(ee[0] - sm._prev_ee[0]))
        ended = sm._ended_by is not None
        sm._settle_carry(ee, moved, 0.0, da, k)
        out.append((dict(sm._sn), sm._ended_by if not ended else 'already', list(sm.settle_log[-1][8])))
        sm._prev_ee = ee
        x = x_new
    return out


def test_v77c():
    print('21. V7.7-C: carry changeover B / C1 / C2 (on V7.7-B)')
    try:
        import torch
    except ImportError:
        print('   skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    old = (v7.SETTLE_VH, v7.SETTLE_DA)
    v7.SETTLE_VH, v7.SETTLE_DA = 2.0 ** -16, 2.0 ** -17          # binary-exact limits for the edge cases
    try:
        g = [0.5, 0.25, 1.0]
        st = [0.25, 0.25, 1.0]                                    # carry along +x
        vh, dl, tiny = 2.0 ** -16, 2.0 ** -17, 2.0 ** -40
        cases = [
            ('speed at the limit (+)', [(0.0, 0, False)] + [(vh, 0.0, False)] * 3, (3, 3, 3)),
            ('speed at the limit (-)', [(0.0, 0, False)] + [(-vh, 0.0, False)] * 3, (3, 3, 3)),
            ('speed just past (+)', [(0.0, 0, False)] + [(vh + tiny, 0.0, False)] * 3, (3, 0, 0)),
            ('speed just past (-)', [(0.0, 0, False)] + [(-vh - tiny, 0.0, False)] * 3, (3, 0, 0)),
            ('da at the limit (+/-)', [(0.0, 0, False), (0.0, dl, False), (0.0, -dl, False), (0.0, dl, False)], (3, 3, 3)),
            ('da just past', [(0.0, 0, False)] + [(0.0, dl + tiny, False)] * 3, (3, 3, 0)),
            ('two passes then a miss', [(0.0, 0, False), (0.0, 0.0, False), (0.0, 0.0, False), (vh * 2, 0.0, False), (0.0, 0.0, False)], (4, 1, 1)),
            ('hold resets C1 / C2', [(0.0, 0, False), (0.0, 0.0, False), (0.0, 0.0, True), (0.0, 0.0, False)], (3, 1, 1)),
            ('no previous reading', [(0.0, 0.0, False)], (0, 0, 0)),
            ('da missing', [(0.0, None, False), (0.0, None, False), (0.0, None, False)], (2, 2, 0)),
        ]
        for name, seq, want in cases:
            for mode in ('b', 'c1', 'c2'):
                sm = _settle_sm(v7, torch, mode, st, g)
                out = _feed(sm, torch, seq)
                got = tuple(out[-1][0][k] for k in ('b', 'c1', 'c2'))
                check(got == want, f'{name} [{mode}]: counters {got} want {want}, fails {out[-1][2]}')
                ends = [i for i, o in enumerate(out) if o[1] == 'settled']
                exp_end = next((i for i, o in enumerate(out) if o[0][mode] >= 3), None)
                check((ends[0] if ends else None) == exp_end, f'{name} [{mode}]: ended at {ends} want {exp_end}')
            print(f'   {name}: counters B/C1/C2 {want}')
        sm = _settle_sm(v7, torch, 'c2', st, [st[0] + 5e-5, st[1], st[2]])      # 0.05 mm < MIN_XY: no direction
        out = _feed(sm, torch, [(0.0, 0, False)] + [(vh * 4, dl * 4, False)] * 3, start_x=st[0])
        check(tuple(out[-1][0].values()) == (3, 3, 3) and 'no_dir' in out[-1][2] and sm._s_nodir == 4, f'short move: {out[-1]}')
        print('   short move (0.05 mm, no direction): C1 / C2 fall back to B and are logged as no_dir')
    finally:
        v7.SETTLE_VH, v7.SETTLE_DA = old
    # state machine
    sag = (0.0004, -0.003, -0.0015)
    for dt in (torch.float64, torch.float32):
        for name, blue, pink in (('carry +x', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            res = {}
            for mode in ('b', 'c1', 'c2'):
                env = StubEnv(blue, pink, [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag, dtype=dt)
                sm = v7.CupStackingStateMachineV7()
                sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                             along_damp=True, along_aw=True, settle_mode=mode)
                sm.reset()
                acts, k = [], 0
                while not sm.is_episode_done and k < 4000:
                    a = sm.get_action(env)
                    acts.append(a[0, :3].tolist())
                    env.step(a)
                    sm.after_step(env)
                    sm.advance()
                    k += 1
                sm.finish_checks()
                res[mode] = (sm, acts)
            tag = f'{str(dt)[-7:]} {name}'
            sb, ab = res['b']
            check(sb.variant == 'V7.7-B' and res['c1'][0].variant == 'V7.7-C1' and res['c2'][0].variant == 'V7.7-C2', f'{tag}: variants')
            st_b = sb.moves['carry']['settle']
            cb = next(i for i, x in enumerate(sb.log) if x[1] == 5)              # first place step under B
            line = []
            for mode in ('c1', 'c2'):
                s_, a_ = res[mode]
                check(a_[:cb] == ab[:cb], f'{tag} {mode}: commands differ from B before B changes over')
                stt = s_.moves['carry']['settle']
                check(stt['first_b'] == st_b['first_b'] and stt['settle_step'] == stt['first_' + mode], f'{tag} {mode}: {stt}')
                # recompute the counters from the logged fields
                n = dict(b=0, c1=0, c2=0)
                ok = True
                for row in s_.settle_log:
                    xy, mv_, vh_, da_, fl = row[3], row[4], row[5], row[7], row[8]
                    base = xy < 3.0 and mv_ is not None and mv_ < 0.3
                    c1 = base and vh_ is not None and abs(vh_) <= 0.02 + 1e-9 and 'held' not in fl
                    c2 = c1 and da_ is not None and abs(da_) <= 0.01 + 1e-9
                    for kk, v in (('b', base), ('c1', c1), ('c2', c2)):
                        n[kk] = n[kk] + 1 if v else 0
                    ok &= [n['b'], n['c1'], n['c2']] == row[9:12]
                check(ok, f'{tag} {mode}: logged counters do not follow the logged fields')
                fp = next(i for i, x in enumerate(s_.log) if x[1] == 5)
                check(math.dist(a_[fp][:2], a_[fp - 1][:2]) < 1e-6, f'{tag} {mode}: place jump')
                check(not s_.capped and not s_.cmd_check_summary['cmd_violated'] and s_.along['n_step_over'] == 0, f'{tag} {mode}: cap / command')
                line.append(f'{mode} ends at {stt["settle_step"]} (+{stt["settle_step"] - st_b["settle_step"]})')
            print(f'   {tag}: B first {st_b["first_b"]} = changeover {st_b["settle_step"]}; C1 first {res["c1"][0].moves["carry"]["settle"]["first_c1"]}, '
                  f'C2 first {res["c2"][0].moves["carry"]["settle"]["first_c2"]}; ' + ', '.join(line) + '; same commands up to B\'s changeover')
    # forced wait: tight C2 limits -> the carry goes on past B's changeover with the control still updating
    old = (v7.SETTLE_VH, v7.SETTLE_DA)
    v7.SETTLE_VH, v7.SETTLE_DA = 2e-8, 2e-8
    try:
        runs = {}
        for mode in ('b', 'c2'):
            env = StubEnv([8.90, 6.45, 1.0], [9.10, 6.45, 1.0], [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag)
            sm = v7.CupStackingStateMachineV7()
            sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                         along_damp=True, along_aw=True, settle_mode=mode)
            sm.reset()
            acts, k = [], 0
            while not sm.is_episode_done and k < 4000:
                a = sm.get_action(env)
                acts.append(a[0, :3].tolist())
                env.step(a)
                sm.after_step(env)
                sm.advance()
                k += 1
            sm.finish_checks()
            runs[mode] = (sm, acts)
        (sb, ab), (sc, ac) = runs['b'], runs['c2']
        cb = next(i for i, x in enumerate(sb.log) if x[1] == 5)
        stb, stc = sb.moves['carry']['settle'], sc.moves['carry']['settle']
        carry_rows = [x for x in sc.along_log if x[1] == 4]
        after = [x for x in carry_rows if x[0] >= sb.log[cb][0]]
        check(ac[:cb] == ab[:cb] and stc['settle_step'] > stb['settle_step'] and not sc.capped, f'forced wait: {stb} {stc}')
        check(len(after) == stc['settle_step'] - stb['settle_step'], f'forced wait: along rows while waiting {len(after)}')
        fp = next(i for i, x in enumerate(sc.log) if x[1] == 5)
        check(math.dist(ac[fp][:2], ac[fp - 1][:2]) < 1e-6, 'forced wait: place jump')
        print(f'   tight C2 limits (2e-5 mm): B changes over at {stb["settle_step"]}, C2 at {stc["settle_step"]} (+{stc["settle_step"] - stb["settle_step"]} '
              f'steps, the along control kept running: {len(after)} rows), same commands up to B\'s changeover, no cap, no place jump')
    finally:
        v7.SETTLE_VH, v7.SETTLE_DA = old
    # forced cap: an impossible speed limit -> C1 never passes -> 400-step cap, rejected
    old = v7.SETTLE_VH
    v7.SETTLE_VH = -1.0
    try:
        env = StubEnv([8.90, 6.45, 1.0], [9.10, 6.45, 1.0], [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag)
        sm = v7.CupStackingStateMachineV7()
        sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                     along_damp=True, along_aw=True, settle_mode='c1')
        sm.reset()
        k = 0
        while not sm.is_episode_done and k < 4000:
            env.step(sm.get_action(env))
            sm.after_step(env)
            sm.advance()
            k += 1
        sm.finish_checks()
        check(4 in sm.capped and any('capped phase 5 (hand not settled)' in x for x in sm.reject_reasons), f'forced cap: {sm.capped} {sm.reject_reasons}')
        print(f'   impossible C1 limit: carry capped at 400 steps and rejected ({[x for x in sm.reject_reasons if "capped" in x]})')
    finally:
        v7.SETTLE_VH = old
    sm.reset()
    check(sm.settle_log == [] and sm._sn == dict(b=0, c1=0, c2=0) and sm.settle_mode == 'c1', 'reset: V7.7-C state')
    for kw, want in ((dict(settle_mode='c2'), 'custom'),):
        s2 = v7.CupStackingStateMachineV7()
        s2.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True, along_damp=True, **kw)
        check(s2.variant == want, f'C2 on V7.7-A: variant {s2.variant}')
    try:
        v7.CupStackingStateMachineV7().configure(settle_mode='c3')
        check(False, 'settle_mode c3 accepted')
    except ValueError:
        pass
    print('   reset clears the counters and log; C2 on another base is custom; an unknown mode is refused')


# ---------------------------------------------------------------- 22. V7.8
def test_v78():
    print('22. V7.8: tail integral gain 0.03 for R <= 12 nominal steps (on V7.7-B)')
    z = 1.16
    rate, kv, dlim = prof.AlongFeedback.RATE, prof.AlongFeedback.KV, prof.AlongFeedback.D_LIM
    lines = [('+x 200 mm', [8.90, 6.45, z], [9.10, 6.45, z]), ('-x 200 mm', [9.10, 6.45, z], [8.90, 6.45, z]),
             ('diag (0.91,-0.41) 250 mm', [8.90, 6.50, z], [8.90 + 0.25 * 0.91032, 6.50 - 0.25 * 0.4139, z]),
             ('short 40 mm', [8.90, 6.45, z], [8.94, 6.45, z])]
    pre = 30                                   # fed step j: R = 29 - j; release at j = 9; R 13 at j 16, 12 at j 17, 0 from j 29
    es = [0.2] * 5 + [0.6, 0.8, 1.0, 1.2] + [1.6, 1.4, 1.2, 1.0, 0.8, 0.6, 0.5] + [0.5, 0.45, 0.4, 0.3, -0.3, -0.5, 0.4, 0.4] \
         + [0.6] * 3 + [0.3] * 10
    held = [0] * 5 + [1] * 4 + [0] * 7 + [0] * 8 + [0, 1, 1] + [0] * 10
    for name, a0, g in lines:
        rt, alt = _damp_run(a0, g, es, held, True, pre=pre, aw=True, tail=True)
        rb, alb = _damp_run(a0, g, es, held, True, pre=pre, aw=True, tail=False)
        first = next(k for k, x in enumerate(rt) if x['lt'] is not None and x['lt'][3] == 'tail')
        check([x['cmd'] for x in rt[:first]] == [x['cmd'] for x in rb[:first]] and rt[first]['R'] == 12, f'{name}: first tail step {first} R {rt[first]["R"]}')
        bad = []
        for k, x in enumerate(rt):
            if 'held' in x['fl']:
                if x['lt'] is not None:
                    bad.append((k, 'held step has a tail row'))
                continue
            if x['lt'] is None:
                continue
            R, ki_eff, req, why = x['lt']
            if R != x['R']:
                bad.append((k, 'R', R, x['R']))
            want = 0.03 if (R <= 12 and k >= 9) else 0.10
            if abs(ki_eff - want) > 1e-15 or (why == 'tail') != (want == 0.03):
                bad.append((k, 'gain', R, ki_eff, why))
            ei = x['law'][2] if x['law'] is not None else x['e']     # before the release the integral input is e
            di = min(max(ki_eff * x['w'] * ei, -rate), rate)
            if abs(req - ki_eff * x['w'] * ei) > 1e-18:
                bad.append((k, 'request'))
            if x['ld'] is not None:                                   # damped (after the release): I / D split
                i_base = rt[k - 1]['a'] if 'held' in rt[k - 1]['fl'] else x['i_prev']
                if 'damp_clip' not in x['fl'] and abs(x['I'] - (i_base + di)) > 1e-15:
                    bad.append((k, 'I', x['I'], i_base + di))
            if (x['ld'] is not None and abs(x['a'] - x['I'] - x['D']) > 1e-15) or abs(x['a'] - x['a_prev']) > rate + 1e-15:
                bad.append((k, 'invariant'))
        check(not bad, f'{name}: {bad[:3]}')
        Rs = [x['R'] for x in rt]
        check(Rs[16] == 13 and Rs[17] == 12 and all(r == 0 for r in Rs[29:]), f'{name}: R sequence {Rs[14:32]}')
        k13 = 16
        check(rt[k13]['lt'][1] == 0.10 and rt[17]['lt'][1] == 0.03, f'{name}: R 13 / 12 gains')
        # a step with |0.10 w e_I| > 0.05 but |0.03 w e_I| < 0.05: the request shrinks, no clip
        x = rt[first]
        print(f'   {name}: same as V7.7-B for {first} steps; R 13 -> Ki 0.10, R 12 -> 0.03, R 0 after arrival; dI request at the first '
              f'tail step {mm(x["lt"][2])} mm (Ki 0.10 would ask {mm(0.10 * x["w"] * x["law"][2])}); held steps keep the '
              f'hold rule; a max {mm(max(r["a"] for r in rb))} -> {mm(max(r["a"] for r in rt))} mm')
    # no release: never held -> the tail gain is never used, identical to V7.7-B
    es2, h2 = [0.4] * 40, [0] * 40
    rt, alt = _damp_run(lines[0][1], lines[0][2], es2, h2, True, pre=pre, aw=True, tail=True)
    rb, alb = _damp_run(lines[0][1], lines[0][2], es2, h2, True, pre=pre, aw=True, tail=False)
    check([x['cmd'] for x in rt] == [x['cmd'] for x in rb] and alt.first_tail is None and alt.count['tail_no_release'] > 0,
          f'no release: {alt.count}')
    # a real guard hold keeps k (R does not move)
    mv = prof.SCurveMove(lines[0][1], lines[0][2], n_dec=150, brake_steps=prof.BRAKE_STEPS)
    for _ in range(mv.planned_steps - 10):
        mv.step()
    gx = lines[0][2]
    k0 = mv.k
    mv.step([gx[0] - 0.0001, gx[1], gx[2]], [gx[0] - 0.0003, gx[1], gx[2]])
    check(mv.last_held and mv.k == k0, f'guard hold advanced k {k0} -> {mv.k}')
    print('   never held -> tail gain unused (no_release), same as V7.7-B; a real guard hold leaves k (so R) unchanged')
    # toy hand, long wait after the arrival (no changeover): V7.7-B vs V7.8
    a0, g = lines[0][1], lines[0][2]
    print('   toy hand (springy, guard 4 steps) + lead, -3 mm lateral, 300 steps after the nominal arrival: V7.7-B -> V7.8 (toy, not the robot)')
    for lead in (0.3, 0.72):
        out = {}
        for tl in (False, True):
            move = prof.SCurveMove(a0, g, n_dec=150, brake_steps=prof.BRAKE_STEPS)
            lat = prof.LateralFeedback(a0, g, True)
            al = prof.AlongFeedback(lat, True, ki=0.10, hold_retreat=True, damp=True, anti_windup=True, tail=tl)
            toy = ToyHand(a0, 0.05, 0.12)
            h = hp = None
            past, arr = [], None
            for i in range(move.planned_steps + 900):
                r_prev = move.ref()
                ref = move.step(h, hp)
                lat.step(move, ref, h if h is not None else ref)
                c = al.step(move, r_prev, ref, h if h is not None else ref, hp)
                p_ = toy(c)
                hp, h = h, [p_[0] + lead / 1000, p_[1] - 0.003, p_[2]]
                past.append((h[0] - g[0]) * 1000)
                if arr is None and move.done:
                    arr = i
                if arr is not None and i >= arr + 300:
                    break
            tail_w = past[arr:arr + 300]
            last = past[-100:]
            out[tl] = (max(past), max(last) - min(last), sorted(past[-10:])[4], al.count['reversals'])
        print(f'      lead {lead:.2f}: max {out[False][0]:.4f} -> {out[True][0]:.4f}, last-100 peak-to-peak {out[False][1]:.4f} -> {out[True][1]:.4f}, '
              f'end {out[False][2]:+.4f} -> {out[True][2]:+.4f}, reversals {out[False][3]} -> {out[True][3]}')
    try:
        import torch
    except ImportError:
        print('   state machine part skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0004, -0.003, -0.0015)
    for dt in (torch.float64, torch.float32):
        for name, blue, pink in (('carry +x', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            for mode in ('b', 'c2'):
                res = {}
                for tl in (False, True):
                    env = StubEnv(blue, pink, [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag, dtype=dt)
                    sm = v7.CupStackingStateMachineV7()
                    sm.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                                 along_damp=True, along_aw=True, settle_mode=mode, along_tail=tl)
                    sm.reset()
                    acts, k = [], 0
                    while not sm.is_episode_done and k < 4000:
                        a = sm.get_action(env)
                        acts.append(a[0, :3].tolist())
                        env.step(a)
                        sm.after_step(env)
                        sm.advance()
                        k += 1
                    sm.finish_checks()
                    res[tl] = (sm, acts)
                (s0, a0_), (s1, a1) = res[False], res[True]
                tag = f'{str(dt)[-7:]} {name} {mode}'
                want = ('V7.7-B', 'V7.8') if mode == 'b' else ('V7.7-C2', 'V7.8-C2')
                check((s0.variant, s1.variant) == want, f'{tag}: variants {s0.variant} / {s1.variant}')
                first = next((x[0] for x in s1.along_log if 'tail' in x[6]), None)
                idx = next((i for i, x in enumerate(s1.log) if first is not None and x[0] == first), len(a1))
                check(a0_[:idx] == a1[:idx], f'{tag}: commands differ before the first tail step')
                check(all(len(x) == 24 for x in s1.along_log), f'{tag}: along_log columns')
                cs = s1.cmd_check_summary
                check(not cs['cmd_violated'] and s1.along['n_step_over'] == 0 and s1.along['infeasible'] == 0 and not s1.capped, f'{tag}: command / cap')
                fp = next(i for i, x in enumerate(s1.log) if x[1] == 5)
                check(math.dist(a1[fp][:2], a1[fp - 1][:2]) < 1e-6, f'{tag}: place jump')
                if mode == 'b':
                    print(f'   {tag}: same commands as {want[0]} for {idx} steps (first tail step total {first}); tail steps {s1.along.get("tail_steps")}, '
                          f'past goal {s0.moves["carry"]["overshoot"]["max_hand_mm"]} -> {s1.moves["carry"]["overshoot"]["max_hand_mm"]} mm, '
                          f'changeover {s0.moves["carry"].get("settle_step")} -> {s1.moves["carry"].get("settle_step")}')
    s1.reset()
    check(s1._along is None and s1.along_log == [] and s1.tail_params['enabled'], 'reset: V7.8 state')
    for kw, want in ((dict(along_ki=0.10, hold_retreat=True, along_damp=True, along_tail=True), 'custom'),
                     (dict(along_ki=0.10, hold_retreat=True, along_damp=True, along_aw=True, along_tail=True, along_tail_ki=0.05), 'custom')):
        s2 = v7.CupStackingStateMachineV7()
        s2.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, **kw)
        check(s2.variant == want, f'{kw}: variant {s2.variant}')
    try:
        v7.CupStackingStateMachineV7().configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_tail=True)
        check(False, 'along_tail without along_fb accepted')
    except ValueError:
        pass
    print('   reset clears the state; tail on other bases or gains is custom; without along_fb refused')


# ---------------------------------------------------------------- 23. V7.9
def test_v79():
    print('23. V7.9: first carry guard window look-ahead H = 6 (later windows and phase 1 keep 4)')
    # exact binary numbers: start 0, goal 0.25 m along +x
    st, gl = [0.0, 0.0, 0.0], [0.25, 0.0, 0.0]

    def to_decel(m):
        while m.k < m.dec_start:
            m.step()

    def hp(rem, v):                      # hand / previous hand for a remaining distance and speed along +x
        h = gl[0] - rem
        return [h, 0.0, 0.0], [h - v, 0.0, 0.0]

    v = 2 ** -10                         # ~0.98 mm/step
    # (a) first window in the decel with H = 6, kept while s - 4v > 0, then back to 4
    m = prof.SCurveMove(st, gl, n_dec=150, brake_steps=4, first_brake_steps=6)
    to_decel(m)
    seq = [(5.5 * v, v), (5.0 * v, v), (8 * v, v), (5.5 * v, v), (3.5 * v, v)]
    out = []
    for rem, sp in seq:
        k0 = m.k
        m.step(*hp(rem, sp))
        out.append((m.last_held, m.last_guard[0], m.last_guard[4], m.k - k0))
    want = [(True, 6, 'first_decel', 0), (True, 6, 'first_window', 0), (False, 6, 'first_window', 1),
            (False, 4, 'after_first', 1), (True, 4, 'after_first', 0)]
    check(out == want, f'(a) {out}')
    check(m.first_window['H'] == 6 and m.first_window['end'] - m.first_window['start'] == 1 and m.windows == 2, f'(a) window {m.first_window}')
    # same hands with first_brake None: only s - 4v <= 0 holds
    m0 = prof.SCurveMove(st, gl, n_dec=150, brake_steps=4)
    to_decel(m0)
    o0 = []
    for rem, sp in seq:
        m0.step(*hp(rem, sp))
        o0.append((m0.last_held, m0.last_guard[0], m0.last_guard[4]))
    check(o0 == [(False, 4, 'base')] * 4 + [(True, 4, 'base')], f'(a) original {o0}')
    # (b) a window before the decel uses 4 and is the first one
    m = prof.SCurveMove(st, gl, n_dec=150, brake_steps=4, first_brake_steps=6)
    for _ in range(5):
        m.step()
    m.step(*hp(3 * v, v))
    r1 = (m.last_held, m.last_guard[0], m.last_guard[4])
    m.step(*hp(5 * v, v))                # 5v - 4v > 0: window ends (it ran with 4)
    r2 = (m.last_held, m.last_guard[0], m.last_guard[4])
    to_decel(m)
    m.step(*hp(5.5 * v, v))
    r3 = (m.last_held, m.last_guard[0], m.last_guard[4])
    check((r1, r2, r3) == ((True, 4, 'before_decel'), (False, 4, 'first_window'), (False, 4, 'after_first'))
          and m.first_window['H'] == 4, f'(b) {r1} {r2} {r3} {m.first_window}')
    # (c) v = 0, v < 0, equality s = 6v, missing hand inside the window
    m = prof.SCurveMove(st, gl, n_dec=150, brake_steps=4, first_brake_steps=6)
    to_decel(m)
    m.step(*hp(0.0, 0.0))
    c1 = m.last_held
    m.step(*hp(1 * v, -v))
    c2 = m.last_held
    m.step(*hp(6 * v, v))
    c3 = (m.last_held, m.last_guard[2] * 6 == m.last_guard[1])
    m.step(None, None)                   # no data: the window ends, the reference advances
    c4 = (m.last_held, m.last_guard, m._first_done)
    m.step(*hp(5.5 * v, v))
    c5 = (m.last_held, m.last_guard[0])
    check((c1, c2, c3, c4, c5) == (False, False, (True, True), (False, None, True), (False, 4)), f'(c) {c1} {c2} {c3} {c4} {c5}')
    # (d) short move (40 mm) and after the arrival: no hold, R past the end
    m = prof.SCurveMove(st, [0.04, 0.0, 0.0], n_dec=150, brake_steps=4, first_brake_steps=6)
    to_decel(m)
    m.step([0.04 - 5.5 * v, 0, 0], [0.04 - 6.5 * v, 0, 0])
    d1 = (m.last_held, m.last_guard[0])
    while not m.done:
        m.step()
    m.step([0.04 - 5.5 * v, 0, 0], [0.04 - 6.5 * v, 0, 0])
    check(d1 == (True, 6) and not m.last_held and m.last_guard is None, f'(d) {d1} {m.last_held}')
    print('   unit: H 6 in the first decel window, kept while s - 4v > 0, then 4; pre-decel window = first (4); v <= 0 no hold; '
          's = 6v holds; missing hand ends the window; short move; no guard after the arrival')
    try:
        import torch
    except ImportError:
        print('   state machine part skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0004, -0.003, -0.0015)
    base = dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                along_damp=True, along_aw=True, along_tail=True, settle_mode='c2')
    for dt in (torch.float64, torch.float32):
        for name, blue, pink in (('carry +x', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            res = {}
            for H in (None, 6):
                env = StubEnv(blue, pink, [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag, dtype=dt)
                sm = v7.CupStackingStateMachineV7()
                sm.configure(**base, carry_first_brake=H)
                sm.reset()
                acts, k, ab = [], 0, None
                while not sm.is_episode_done and k < 4000:
                    a = sm.get_action(env)
                    if sm._along is not None:
                        ab = sm._along.brake
                    acts.append(a[0, :3].tolist())
                    env.step(a)
                    sm.after_step(env)
                    sm.advance()
                    k += 1
                sm.finish_checks()
                res[H] = (sm, acts, ab)
            (s0, a0, _), (s1, a1, ab1) = res[None], res[6]
            tag = f'{str(dt)[-7:]} {name}'
            check((s0.variant, s1.variant) == ('V7.8-C2', 'V7.9'), f'{tag}: variants {s0.variant} / {s1.variant}')
            check(s0.guard_log == [] and all(len(x) == 11 for x in s1.guard_log), f'{tag}: guard_log')
            # first step where H = 6 holds but s - 4v > 0
            div = next((x for x in s1.guard_log if x[8] and x[3] == 6 and x[6] > 0), None)
            idx = next((i for i, x in enumerate(s1.log) if div is not None and x[0] == div[0]), len(a1))
            check(a0[:idx] == a1[:idx], f'{tag}: commands differ before the first H=6-only hold')
            check(all(x[3] == 4 for x in s1.guard_log if x[10] in ('after_first', 'before_decel', 'base')), f'{tag}: H after the first window')
            check(ab1 == 4 and s1.brake_steps == 4, f'{tag}: along brake steps {ab1}')
            p1_same = [x for x in s0.log if x[1] == 0] == [x for x in s1.log if x[1] == 0]
            check(p1_same, f'{tag}: phase 1 differs')
            cs = s1.cmd_check_summary
            check(not cs['cmd_violated'] and s1.along['n_step_over'] == 0 and s1.along['infeasible'] == 0 and not s1.capped, f'{tag}: command / cap')
            gd = s1.moves['carry'].get('guard')
            print(f'   {tag}: same commands as V7.8-C2 for {idx} steps; first window {gd and gd["first_window"]}, windows {gd and gd["windows"]}; '
                  f'past goal {s0.moves["carry"]["overshoot"]["max_hand_mm"]} -> {s1.moves["carry"]["overshoot"]["max_hand_mm"]} mm; '
                  f'changeover {s0.moves["carry"].get("settle_step")} -> {s1.moves["carry"].get("settle_step")}')
    s1.reset()
    check(s1.guard_log == [] and s1.carry_first_brake == 6, 'reset: V7.9 state')
    for kw, want in ((dict(base, carry_first_brake=5), 'custom'), (dict(base, carry_first_brake=4), 'V7.8-C2'),
                     (dict(base, settle_mode='b', carry_first_brake=6), 'custom')):
        s2 = v7.CupStackingStateMachineV7()
        s2.configure(**kw)
        check(s2.variant == want, f'{kw}: variant {s2.variant}')
    try:
        v7.CupStackingStateMachineV7().configure(**base, carry_first_brake=0)
        check(False, 'carry_first_brake 0 accepted')
    except ValueError:
        pass
    print('   reset clears the guard log; H 5 or another base is custom, H 4 keeps V7.8-C2; H 0 refused')


# ---------------------------------------------------------------- 24. V7.9-B
def test_v79b():
    print('24. V7.9-B: first carry guard window look-ahead H = 5 (existing code, config only)')
    st, gl = [0.0, 0.0, 0.0], [0.25, 0.0, 0.0]

    def to_decel(m):
        while m.k < m.dec_start:
            m.step()

    def hp(rem, v):
        h = gl[0] - rem
        return [h, 0.0, 0.0], [h - v, 0.0, 0.0]

    v = 2 ** -10
    m = prof.SCurveMove(st, gl, n_dec=150, brake_steps=4, first_brake_steps=5)
    to_decel(m)
    seq = [(5.5 * v, v), (4.5 * v, v), (4.5 * v, v), (7 * v, v), (4.5 * v, v), (3.5 * v, v)]
    out = []
    for rem, sp in seq:
        k0 = m.k
        m.step(*hp(rem, sp))
        out.append((m.last_held, m.last_guard[0], m.last_guard[4], m.k - k0))
    want = [(False, 5, 'first_decel', 1), (True, 5, 'first_decel', 0), (True, 5, 'first_window', 0),
            (False, 5, 'first_window', 1), (False, 4, 'after_first', 1), (True, 4, 'after_first', 0)]
    check(out == want, f'(a) {out}')
    check(m.first_window['H'] == 5 and m.windows == 2, f'(a) window {m.first_window}')
    m = prof.SCurveMove(st, gl, n_dec=150, brake_steps=4, first_brake_steps=5)
    to_decel(m)
    m.step(*hp(5 * v, v))
    e1 = (m.last_held, m.last_guard[2] * 5 == m.last_guard[1])
    m = prof.SCurveMove(st, gl, n_dec=150, brake_steps=4, first_brake_steps=5)
    to_decel(m)
    m.step(*hp(5 * v, 0.0))
    z = m.last_held
    m.step(*hp(1 * v, -v))
    n_ = m.last_held
    m = prof.SCurveMove(st, gl, n_dec=150, brake_steps=4, first_brake_steps=5)
    for _ in range(5):
        m.step()
    m.step(*hp(3 * v, v))
    b1 = (m.last_held, m.last_guard[0], m.last_guard[4])
    m.step(*hp(6 * v, v))
    to_decel(m)
    m.step(*hp(4.5 * v, v))
    b2 = (m.last_held, m.last_guard[0], m.last_guard[4])
    check(e1 == (True, True) and not z and not n_ and b1 == (True, 4, 'before_decel') and b2 == (False, 4, 'after_first'),
          f'(b) equality {e1}, v=0 {z}, v<0 {n_}, pre-decel {b1} {b2}')
    print('   unit: s = 5v holds; 4v < s < 5v held only in the first decel window and kept there; back to 4; v <= 0 no hold; '
          'a pre-decel window (4) is the first one')
    try:
        import torch
    except ImportError:
        print('   state machine part skipped: torch not available')
        return
    _install_stub()
    import cup_sm_v7 as v7
    sag = (0.0004, -0.003, -0.0015)
    base = dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                along_damp=True, along_aw=True, along_tail=True, settle_mode='c2')
    for dt in (torch.float64, torch.float32):
        for name, blue, pink in (('carry +x', [8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ('carry -x +y', [9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            res = {}
            for H in (None, 5):
                env = StubEnv(blue, pink, [8.99, 6.31, 1.49], kp=0.05, kd=0.12, held_bias=sag, dtype=dt)
                sm = v7.CupStackingStateMachineV7()
                sm.configure(**base, carry_first_brake=H)
                sm.reset()
                acts, k, ab = [], 0, None
                while not sm.is_episode_done and k < 4000:
                    a = sm.get_action(env)
                    if sm._along is not None:
                        ab = sm._along.brake
                    acts.append(a[0, :3].tolist())
                    env.step(a)
                    sm.after_step(env)
                    sm.advance()
                    k += 1
                sm.finish_checks()
                res[H] = (sm, acts, ab)
            (s0, a0, _), (s1, a1, ab1) = res[None], res[5]
            tag = f'{str(dt)[-7:]} {name}'
            cfg = s1.config_summary()
            check((s0.variant, s1.variant) == ('V7.8-C2', 'custom') and cfg['carry_first_brake'] == 5 and cfg['brake_steps'] == 4
                  and cfg['settle']['mode'] == 'c2', f'{tag}: variant / config {s1.variant} {cfg.get("carry_first_brake")}')
            div = next((x for x in s1.guard_log if x[8] and x[3] == 5 and x[6] > 0), None)
            idx = next((i for i, x in enumerate(s1.log) if div is not None and x[0] == div[0]), len(a1))
            check(a0[:idx] == a1[:idx], f'{tag}: commands differ before the first H=5-only hold')
            check(all(x[3] == 4 for x in s1.guard_log if x[10] in ('after_first', 'before_decel')), f'{tag}: H after the first window')
            check(ab1 == 4 and [x for x in s0.log if x[1] == 0] == [x for x in s1.log if x[1] == 0], f'{tag}: along brake / phase 1')
            cs = s1.cmd_check_summary
            check(not cs['cmd_violated'] and s1.along['n_step_over'] == 0 and s1.along['infeasible'] == 0 and not s1.capped, f'{tag}: command / cap')
            gd = s1.moves['carry'].get('guard')
            print(f'   {tag}: same commands as V7.8-C2 for {idx} steps; first window {gd and gd["first_window"]}, windows {gd and gd["windows"]}; '
                  f'past goal {s0.moves["carry"]["overshoot"]["max_hand_mm"]} -> {s1.moves["carry"]["overshoot"]["max_hand_mm"]} mm; '
                  f'changeover {s0.moves["carry"].get("settle_step")} -> {s1.moves["carry"].get("settle_step")}')


def run_episode(sm, env, limit=4000):
    steps = 0
    while not sm.is_episode_done and steps < limit:
        env.step(sm.get_action(env))
        sm.after_step(env)
        sm.advance()
        steps += 1
    return steps


def main():
    test_plans()
    test_plans(150, '1b. speed plans, V7.1 carry (accel 30 / decel 150)')
    test_diagonal()
    test_diagonal(150, '2b. diagonal 3D moves, V7.1 carry decel (reference only)')
    test_goal_updates()
    test_guard()
    v5 = sys.argv[sys.argv.index('--v5') + 1] if '--v5' in sys.argv else \
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'diagnostics', 'cup_v5_eval.jsonl')
    if os.path.exists(v5):
        test_v5(v5)
    else:
        print('5-6. skipped: no V5 diagnostics at', v5)
    test_state_machine()
    test_lateral()
    test_state_machine_v72()
    test_strict_command()
    test_progress_limiter()
    test_state_machine_v73()
    test_along()
    test_state_machine_v74()
    test_hold_retreat()
    test_state_machine_v75()
    test_v75b()
    test_v76()
    test_v77a()
    test_v77b()
    test_v77c()
    test_v78()
    test_v79()
    test_v79b()
    print('RESULT', 'PASS' if not FAILS else f'FAIL ({len(FAILS)})')
    sys.exit(1 if FAILS else 0)


if __name__ == '__main__':
    main()
