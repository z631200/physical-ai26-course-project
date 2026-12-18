"""V7 motion profile: S-curve (quintic) speed planning along straight lines, and overshoot checks.

Pure Python (math only), so the same code runs in the recorder and in the offline tests
(offline-checks/v7_check.py) without Isaac Sim.

Speed shape per move, with u the time fraction of the accel or decel stretch:
    S(u) = 10u^3 - 15u^4 + 6u^5
    accel  v = v_peak * S(u),  cruise v = v_peak,  decel  v = v_peak * (1 - S(u))
Long moves accelerate in N_ACC steps (~27 mm at 1.8 mm/step) and decelerate in N_DEC steps
(~40.5 mm). Moves shorter than accel + decel drop the cruise and lower the peak: both stretches
are scaled by k = sqrt(L / L_full), which keeps the peak acceleration of the long moves.
The step distances are scaled so that they sum exactly to the move length; the last step has
zero speed, so the reference reaches its goal at rest and never passes it.
"""
import math

V_PEAK = 0.0018   # m per step (60 Hz)
N_ACC = 30        # steps
N_DEC = 45        # steps
MIN_STEPS = 2     # shortest accel or decel stretch
BRAKE_STEPS = 4   # hand guard: hold the reference when the hand would reach the goal within this many steps
MIN_XY = 1e-4     # moves with less horizontal travel than this have no overshoot direction


def s_curve(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (10 - 15 * u + 6 * u * u)


def _shape(n_acc: int, n_dec: int, n_cruise: int):
    acc = [s_curve(i / n_acc) for i in range(1, n_acc + 1)]
    dec = [1 - s_curve(i / n_dec) for i in range(1, n_dec + 1)]
    return acc + [1.0] * n_cruise + dec


def _max_accel(steps):
    v = [0.0] + list(steps)
    return max(abs(y - x) for x, y in zip(v, v[1:]))


def full_length(v_peak=V_PEAK, n_acc=N_ACC, n_dec=N_DEC) -> float:
    """Length of a move that just reaches v_peak, with no cruise (continuous limit)."""
    return v_peak * (n_acc + n_dec) / 2


def plan_steps(length: float, v_peak=V_PEAK, n_acc=N_ACC, n_dec=N_DEC):
    """Per-step travel (m) for a straight move of `length`; sums exactly to it, last entry 0."""
    return plan(length, v_peak, n_acc, n_dec)[0]


def plan(length: float, v_peak=V_PEAK, n_acc=N_ACC, n_dec=N_DEC):
    """(per-step travel, decel steps actually used): the decel stretch is the last entries of the plan."""
    if length <= 0:
        return [], 0
    lf = full_length(v_peak, n_acc, n_dec)
    if length >= lf:
        base = sum(_shape(n_acc, n_dec, 0)) * v_peak
        n_c = max(0, math.ceil((length - base) / v_peak - 1e-12))
        shape = _shape(n_acc, n_dec, n_c)
        nd = n_dec
    else:
        k = math.sqrt(length / lf)
        na, nd = max(MIN_STEPS, round(k * n_acc)), max(MIN_STEPS, round(k * n_dec))
        a_cap = _max_accel([v * v_peak for v in _shape(n_acc, n_dec, 1)])
        while True:
            shape = _shape(na, nd, 0)
            sc = length / sum(shape)
            # rounding the scaled stretches can push the peak speed or the peak accel above the long move's
            if sc <= v_peak and _max_accel([v * sc for v in shape]) <= a_cap * (1 + 1e-9):
                break
            na, nd = na + 1, nd + 1
    scale = length / sum(shape)
    steps = [v * scale for v in shape]
    assert max(steps) <= v_peak * (1 + 1e-9), (length, max(steps))
    return steps, nd


def cumulative(steps, length):
    """Progress after each step; monotone, ends exactly on `length`, never past it."""
    out, s = [], 0.0
    for d in steps:
        s = min(s + d, length)
        out.append(s)
    if out:
        out[-1] = length
    return out


def _sub(a, b):
    return [x - y for x, y in zip(a, b)]


def _norm(a):
    return math.sqrt(sum(x * x for x in a))


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


class SCurveMove:
    """Reference for one straight move, stepped once per control step.

    The goal may move while the move runs (the cups settle after a reset): the reference is the
    planned fraction of the way from the fixed start to the current goal, so it blends into the
    new goal and still ends on it. Each update is recorded.

    Optional hand guard (brake_steps > 0): when the hand, moving at its current speed along the
    path, would reach the goal within brake_steps steps, the reference holds for that step. The
    progress never goes back and never passes the goal.
    """

    def __init__(self, start, goal, v_peak=V_PEAK, n_acc=N_ACC, n_dec=N_DEC, brake_steps=BRAKE_STEPS):
        self.start = list(start)
        self.goal = list(goal)
        self.length0 = _norm(_sub(self.goal, self.start))
        steps, self.n_dec_used = plan(self.length0, v_peak, n_acc, n_dec)
        self.cum = cumulative(steps, self.length0)
        self.dec_start = len(self.cum) - self.n_dec_used     # planned index of the first decel step
        self.last_held = False      # the latest step() held the reference (hand guard)
        self.k = 0                  # next planned step
        self.frac = 0.0             # progress fraction 0..1
        self.brake_steps = brake_steps
        self.holds = 0
        self.goal_updates = []      # (step, shift in m)
        self.steps_taken = 0

    @property
    def planned_steps(self) -> int:
        return len(self.cum)

    @property
    def done(self) -> bool:
        return self.k >= len(self.cum)

    def update_goal(self, goal, eps=1e-6):
        shift = _norm(_sub(goal, self.goal))
        if shift > eps:
            self.goal_updates.append((self.steps_taken, shift))
            self.goal = list(goal)

    def ref(self):
        return [s + self.frac * (g - s) for s, g in zip(self.start, self.goal)]

    def step(self, hand=None, hand_prev=None):
        """Advance one control step and return the new reference."""
        self.steps_taken += 1
        self.last_held = False
        if self.done or self.length0 <= 0:
            self.frac = 1.0
            self.k = len(self.cum)
            return self.ref()
        if self.brake_steps > 0 and hand is not None and hand_prev is not None:
            path = _sub(self.goal, self.start)
            length = _norm(path)
            if length > 0:
                u = [x / length for x in path]
                remaining = _dot(_sub(self.goal, hand), u)
                speed = _dot(_sub(hand, hand_prev), u)
                if speed > 0 and remaining - speed * self.brake_steps <= 0:
                    self.holds += 1
                    self.last_held = True
                    return self.ref()
        new = self.cum[self.k] / self.length0
        self.frac = max(self.frac, min(new, 1.0))
        self.k += 1
        return self.ref()


def smoothstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


class LateralFeedback:
    """V7.2 (PROJECT_HANDOFF.md 2.4.3): bounded proportional feedback across a carry, off by default.

    Fixed basis from the carry start and its goal (grip offset already in the goal): d along, n = (-d_y, d_x)
    to the left. The nominal reference r, the goal and the hand are never changed; only the command c sent
    to the course IK is: c_xy = r_xy + b n, c_z = r_z.
      e_lat    = (r_xy - h_xy) . n, h = hand read before the command runs
      w        = smoothstep(decel steps taken / ramp), ramp = min(RAMP, decel steps of the plan); 0 in accel
                 and cruise, 1 after the curve ends (the hand still settles on the original goal)
      b_target = clip(w Kp e_lat, -limit, +limit);  b moves towards it by at most `rate` per step
      the hand guard holding the reference freezes b; the command step |c_k - c_(k-1)| stays <= v_max
      (the lateral increment shrinks first, the progress along the move is untouched)
    freeze() at the next phase keeps the last b for place, release and retreat (no jump, no more updates).
    Moves with less horizontal travel than MIN_XY have no basis: b stays 0, the command is r.
    Proportional only: no integral, so a held reference or a saturated joint cannot wind it up.
    """
    KP, LIMIT, RATE, RAMP = 0.5, 0.002, 0.00005, 20

    def __init__(self, start, goal, enabled=False, kp=KP, limit=LIMIT, rate=RATE, ramp=RAMP, v_max=V_PEAK):
        dx, dy = goal[0] - start[0], goal[1] - start[1]
        h = math.hypot(dx, dy)
        self.d = (dx / h, dy / h) if h >= MIN_XY else None
        self.n = None if self.d is None else (-self.d[1], self.d[0])
        self.enabled = bool(enabled) and self.n is not None
        self.kp, self.limit, self.rate, self.ramp, self.v_max = kp, limit, rate, int(ramp), v_max
        self.b = 0.0
        self.frozen = False
        self.prev_cmd = None
        self.count = dict(steps=0, active=0, held_frozen=0, limit_clips=0, rate_clips=0, speed_clips=0)
        self.max_abs_b = 0.0
        self.last = None            # (e_lat, w, b_target, flags) of the latest step

    def weight(self, move) -> float:
        ramp = max(1, min(self.ramp, move.n_dec_used))
        return smoothstep((move.k - move.dec_start) / ramp) if move.k > move.dec_start else 0.0

    def offset(self):
        return [0.0, 0.0, 0.0] if self.n is None else [self.b * self.n[0], self.b * self.n[1], 0.0]

    def apply(self, ref):
        o = self.offset()
        return [r + x for r, x in zip(ref, o)]

    def step(self, move, ref, hand):
        """Command for this step of the carry: move has just stepped to `ref`; hand read before the command."""
        self.count['steps'] += 1
        flags = []
        e_lat = w = b_target = None
        if self.enabled and not self.frozen:
            e_lat = (ref[0] - hand[0]) * self.n[0] + (ref[1] - hand[1]) * self.n[1]
            w = self.weight(move)
            if move.last_held:
                self.count['held_frozen'] += 1
                flags.append('held')
            elif w > 0:
                self.count['active'] += 1
                b_target = w * self.kp * e_lat
                if abs(b_target) > self.limit:
                    b_target = math.copysign(self.limit, b_target)
                    self.count['limit_clips'] += 1
                    flags.append('limit')
                db = b_target - self.b
                if abs(db) > self.rate:
                    db = math.copysign(self.rate, db)
                    self.count['rate_clips'] += 1
                    flags.append('rate')
                if self.prev_cmd is not None and db != 0:
                    t = self._speed_ok(ref, db)
                    if t != db:
                        self.count['speed_clips'] += 1
                        flags.append('speed')
                    db = t
                self.b += db
                self.max_abs_b = max(self.max_abs_b, abs(self.b))
        cmd = self.apply(ref)
        self.prev_cmd = cmd
        self.last = (e_lat, w, b_target, flags)
        return cmd

    def _speed_ok(self, ref, db):
        """Largest lateral increment t (same sign as db, |t| <= |db|) with |c_new - c_prev| <= v_max."""
        base = [r + x - p for r, x, p in zip(ref, self.offset(), self.prev_cmd)]   # step with t = 0
        bn = base[0] * self.n[0] + base[1] * self.n[1]
        bb = _dot(base, base)
        disc = bn * bn - bb + self.v_max * self.v_max
        if disc < 0:
            return 0.0
        lo, hi = -bn - math.sqrt(disc), -bn + math.sqrt(disc)       # feasible t in [lo, hi]
        t = min(max(db, lo), hi)
        if t * db < 0:                                               # never push the other way
            return 0.0
        return t

    def freeze(self):
        self.frozen = True

    def summary(self):
        return dict(enabled=self.enabled, kp=self.kp, limit_mm=round(self.limit * 1000, 4),
                    rate_mm=round(self.rate * 1000, 4), ramp=self.ramp,
                    dir=None if self.d is None else [round(c, 5) for c in self.d],
                    final_b_mm=round(self.b * 1000, 4), max_abs_b_mm=round(self.max_abs_b * 1000, 4),
                    frozen=self.frozen, **self.count)


class OvershootMonitor:
    """Signed travel past a goal along the horizontal direction of the move, in metres.

    d = horizontal unit vector from the move start to the goal. e = (p_xy - goal_xy) . d:
    negative before the goal, zero on its plane, positive past it. Every positive value counts.
    Moves without horizontal travel (< MIN_XY) report the largest xy drift instead.
    """

    def __init__(self, start, goal):
        dx, dy = goal[0] - start[0], goal[1] - start[1]
        n = math.hypot(dx, dy)
        self.dir = (dx / n, dy / n) if n >= MIN_XY else None
        self.goal = list(goal)
        self.n = 0
        self.max_ref = -math.inf
        self.max_hand = -math.inf
        self.first_hand_over = None
        self.first_ref_over = None
        self.max_hand_step = None
        self.max_drift = 0.0

    def update_goal(self, goal):
        self.goal = list(goal)

    def e(self, p):
        if self.dir is None:
            return None
        return (p[0] - self.goal[0]) * self.dir[0] + (p[1] - self.goal[1]) * self.dir[1]

    def update(self, ref, hand):
        self.n += 1
        if self.dir is None:
            self.max_drift = max(self.max_drift, math.hypot(hand[0] - self.goal[0], hand[1] - self.goal[1]))
            return
        er, eh = self.e(ref), self.e(hand)
        if er > self.max_ref:
            self.max_ref = er
        if er > 0 and self.first_ref_over is None:
            self.first_ref_over = self.n
        if eh > self.max_hand:
            self.max_hand, self.max_hand_step = eh, self.n
        if eh > 0 and self.first_hand_over is None:
            self.first_hand_over = self.n

    @property
    def violated(self) -> bool:
        return self.dir is not None and (self.max_ref > 0 or self.max_hand > 0)

    def summary(self):
        mm = lambda v: None if v is None or v == -math.inf else round(v * 1000, 4)
        return dict(dir=None if self.dir is None else [round(c, 5) for c in self.dir], steps=self.n,
                    max_ref_mm=mm(self.max_ref), max_hand_mm=mm(self.max_hand),
                    first_ref_over=self.first_ref_over, first_hand_over=self.first_hand_over,
                    max_hand_step=self.max_hand_step, max_drift_mm=round(self.max_drift * 1000, 4),
                    violated=self.violated)


# ---------------------------------------------------------------- V7.1 per-segment measurement
# Rows of a paired log: total, phase, ref xyz, hand xyz, blue xyz, pink xyz, width[, v_jac xyz (m/s)].
# In a paired row the hand, cups and width are measured AFTER the command of that row was executed.
STEP_S = 1 / 60                 # control step (s)
DESCENTS = {1: 0, 5: 4}         # vertical phase -> horizontal phase before it (V7 numbering, 0-based)
HORIZONTAL = (0, 4)


def pair_pre_log(log):
    """Turn a pre-step log (hand read before the command ran) into paired rows: the hand after step t
    is the hand read before step t+1. The last row has no successor and is dropped."""
    out = []
    for a, b in zip(log, log[1:]):
        out.append(list(a[:5]) + list(b[5:15]) + [None, None, None])
    return out


def _proj(p, o, d):
    """Along and lateral components (m) of p - o for the horizontal unit vector d."""
    x, y = p[0] - o[0], p[1] - o[1]
    return x * d[0] + y * d[1], -x * d[1] + y * d[0]


def segment_metrics(rows, dirs):
    """Per phase: steps, horizontal overshoot / lateral error, end velocity, descent drift.

    dirs: {phase: horizontal unit vector of that move} for the horizontal phases (from the
    overshoot monitor). Descents use the direction of the move before them. All lengths in mm,
    velocities in mm/step. Values are unrounded floats rounded only for the output."""
    r4 = lambda v: None if v is None else round(v, 4)
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(int(r[1]), []).append(i)
    out = {}
    for ph, idx in sorted(by.items()):
        first, last = rows[idx[0]], rows[idx[-1]]
        m = dict(steps=len(idx), first_total=int(first[0]))
        hand = [rows[i][5:8] for i in idx]
        h0 = rows[idx[0] - 1][5:8] if idx[0] > 0 else hand[0]   # hand when the phase started
        m['xy_drift_max_mm'] = r4(1000 * max(math.hypot(h[0] - h0[0], h[1] - h0[1]) for h in hand))
        d = dirs.get(ph) if ph in HORIZONTAL else dirs.get(DESCENTS.get(ph))
        if ph in HORIZONTAL and d:
            goal = last[2:5]                       # the reference stands on the goal at the end
            al = [_proj(h, goal, d) for h in hand]
            k = max(range(len(al)), key=lambda j: al[j][0])
            m.update(over_max_mm=r4(1000 * al[k][0]), over_step=k + 1,
                     first_over_step=next((j + 1 for j, a in enumerate(al) if a[0] > 0), None),
                     lat_max_mm=r4(1000 * max(abs(a[1]) for a in al)))
            if len(idx) > 1:
                pa, pb = rows[idx[-2]][5:8], rows[idx[-1]][5:8]
                va, vl = _proj(pb, pa, d)
                m.update(end_v_along=r4(1000 * va), end_v_lat=r4(1000 * vl))
            vj = last[15:18] if len(last) >= 18 and last[15] is not None else None
            if vj is not None:
                va, vl = _proj([vj[0], vj[1]], [0, 0], d)
                m.update(end_vjac_along=r4(1000 * va * STEP_S), end_vjac_lat=r4(1000 * vl * STEP_S))
        if ph in DESCENTS and d:
            goal_prev = first[2:5]                 # reference xy = the goal of the move before
            cross = [_proj(h, goal_prev, d) for h in hand]
            drift = [_proj(h, h0, d) for h in hand]
            k = max(range(len(cross)), key=lambda j: cross[j][0])
            kd = max(range(len(drift)), key=lambda j: drift[j][0])
            m.update(cross_prev_goal_max_mm=r4(1000 * cross[k][0]), cross_step=k + 1,
                     drift_along_max_mm=r4(1000 * drift[kd][0]), drift_step=kd + 1,
                     drift_lat_max_mm=r4(1000 * max(abs(a[1]) for a in drift)))
        if ph == 5:
            b, p = rows[idx[0] - 1][8:11] if idx[0] > 0 else first[8:11], rows[idx[0] - 1][11:14] if idx[0] > 0 else first[11:14]
            m['cups_xy_at_place_start_mm'] = r4(1000 * math.hypot(b[0] - p[0], b[1] - p[1]))
        out[ph] = m
    return out


def jacobian_check(rows):
    """Compare J_pos(q) q_dot (world, after the step) with the hand position difference.

    The difference over step t is the mean velocity during the step; it is compared with the mean of
    the Jacobian velocity after steps t-1 and t. Returns mm/step statistics, or None without data."""
    errs, n = [], 0
    for a, b in zip(rows, rows[1:]):
        if len(a) < 18 or a[15] is None or b[15] is None:
            continue
        diff = [(b[5 + i] - a[5 + i]) * 1000 for i in range(3)]
        vj = [(a[15 + i] + b[15 + i]) / 2 * 1000 * STEP_S for i in range(3)]
        errs.append(math.dist(diff, vj))
        n += 1
    if not n:
        return None
    errs.sort()
    return dict(pairs=n, median_mm_per_step=round(errs[n // 2], 4), p95_mm_per_step=round(errs[int(0.95 * (n - 1))], 4),
                max_mm_per_step=round(errs[-1], 4))
