"""Cup Stacking state machine v3 (A' experiment), rewritten on top of the official one.

The official packages/simulator/.../state_machine/cup_stacking.py is not edited.
Inherited unchanged: setup, IK (damped least squares), joint limits, rotation
clamp, random gripper yaw, success check. Controller gains are not touched
(rollout uses stiffness 80 / damping 10, so recording must too).

Changes against v2 (cup_sm_v2.py), from diagnostics/cup_a.jsonl and the v2 test.
Phases 0-1 move exactly as v2. Phase 2 (descent to 8 cm) uses slow-in for a
softer touchdown; the first v3 test slowed it too much (gain 0.15, floor 3 mm)
and the hand closed 1.2 cm too high (empty grasp), so it now uses the same
gain 0.3 / floor 8 mm as the later phases. Grasp and lift:
  0. Light-press grasp: the official grasp target is the cup root, ~8 cm below the
     reachable height, so the blocked hand pressed ~10x harder, slid ~2-3 cm in +y
     dragging the closed cup (it tilted ~15 deg once), then sprang up at the lift.
     v3 keeps the descent target (8 cm, ~3 mm light press) while closing, for 30
     steps (fingers close in ~5), and blends into the lift.
  0a. Touch-then-press grasp: the palm between the fingers stops on the cup top
     near 8 cm above the cup root, so a fixed 8 cm goal sometimes touched and
     sometimes stopped just above it. Phase 2 now descends (slow-in) towards
     CONTACT_GOAL_DZ, below the cup top; when the hand stops dropping for
     STOP_STEPS steps while still above that goal, the contact height is stored
     and the goal becomes contact - PRESS. The grasp holds that light press.
     Below SOFT_ZONE_DZ the step is capped at SOFT_STEP, so the palm meets the cup
     slowly: at the 8 mm floor it hit the cup, sprang back 2-3 mm and lifted the
     cup ~0.9 mm. The contact height is the lowest hand height in the phase.
  0c. Straight vertical lifts ('lift' after the grasp, 'rise' after the release):
     scaling the whole error to STEP_MAX left almost no xy correction while the
     goal was far above, and unequal joint lag swung the hand up to 2 cm back
     towards the base mid-lift. The xy error is now corrected first, amplified by
     LATERAL_GAIN, and only the rest of STEP_MAX is used to rise. The release
     rise keeps the xy of the release target.
  0d. Creeping contact: a step cap relative to the measured hand cannot brake an
     arm that still carries speed (contact at 0.45-0.6 mm/step). Inside the soft
     zone the commanded height is a reference that falls at most CREEP_TOP ..
     CREEP_MIN per step, so a hand that runs ahead of it is braked.
  0e. Placing on the pink cup: the align descent swung the hand ~1 cm back, and
     the place phase corrected it while the blue cup already touched the pink
     rim, dragging the pink cup ~5 mm. Align and place now use the xy-first rule,
     aim the carried cup (not the hand) at the pink cup with the hand-cup offset
     (live in align, frozen at place start), and the place descent waits while
     the cup is more than PLACE_XY_TOL off (first PLACE_GATE_STEPS steps only).
     Once the blue cup sits on the pink one (blue root less than TOUCHDOWN_DZ
     above STACK_DZ) the hand xy is frozen where it is: the amplified xy
     correction kept pushing against friction and slid both cups ~6 mm.
  0f. Contact = the hand nearly stopped AND held at least CONTACT_LAG above the
     creeping reference. The speed test alone fired in mid-air, ~1 mm above the
     cup, where the hand had overshot the reference (it was below it) and paused.
  0g. Unload before release: with the 3 mm press kept while opening, only the palm
     pressed the cup top and pushed both cups ~5 mm sideways. A 20-step unload
     phase (still gripping) returns the hand to its height at set-down first.
  0h. Full speed for phases 0, 1, 4, 5 (user's choice): official full step, no
     linear interpolation in phase 0, and these phases end as soon as the hand is
     within ARRIVE_TOL of the goal and nearly stopped (phase steps = maximum).
     ARRIVE_TOL is split into xy (ARRIVE_XY) and z (ARRIVE_Z): with the cup the
     hand sags ~5 mm, so a 3 mm 3-D tolerance always ran the carry to its maximum.
  0i. Soft set-down (replaces the 3 mm press and the unload phase of 0g): the
     blue cup hit the pink one at ~1.2 mm/step, bounced 1-3 mm and pushed it ~5 mm;
     the frozen xy target then dragged the stack until the fingers opened and the
     stored side force pushed it again. Now the place height creeps down like the
     grasp descent (CREEP_TOP -> CREEP_MIN between PLACE_SOFT_TOP and
     PLACE_SOFT_BOTTOM above the resting height, using the live hand-cup height);
     set-down = cup at the stacking height and no longer dropping for
     SETDOWN_STEPS; then the hand holds that height with its xy target following
     the measured hand (no side force), the phase ends SETTLE_STEPS later, and the
     release holds the measured hand pose.
  0b. Vertical lift: the official lift target is the blue cup + 25 cm, but the cup
     moves with the hand, so the goal chased it and a ~3 cm sideways drift (-y, +x)
     was never corrected. v3 fixes the hand's x, y at the start of the lift and
     raises it LIFT_RISE straight up (back to 25 cm above the cup's start height).
The phases after the cup is lifted use the changes below (per-phase flags in PHASES):
  1. Slow-in: the Cartesian step limit shrinks near the phase's final goal
     (step = clamp(SLOW_GAIN * distance, STEP_MIN, STEP_MAX)), so the arm arrives
     with less speed instead of overshooting on the soft PD controller.
  2. Smooth phase changes: the target blends from the previous phase's last
     target to the new one over BLEND_STEPS with a smoothstep curve.
  3. Adaptive placing height: the hand-to-blue-cup height is measured while
     carrying, and the place target is pink + STACK_DZ + that height + CLEARANCE,
     i.e. a light 3 mm press, instead of a fixed 16 cm that pressed ~1.5 cm
     (+3 mm above contact was tried and let the cup drop and tip once).
     The pink alignment height is that contact height + ALIGN_ABOVE.
  5. Overshoot-and-return demos (optional, off by default; CUP_STACKING_PROPOSAL.md step 3):
     the trained policy carried the cup past the pink cup in +X and never came back,
     because no demo ever went past it. With configure_overshoot(), a fraction of the
     episodes first carries to pink + OVERSHOOT along world +X at the 25 cm carry height,
     stops there (same arrival test), then returns to the pink cup and carries on as usual.
     Both legs stay inside phase 5, so phase numbers are unchanged; phase 5 gets
     OVERSHOOT_EXTRA_STEPS more. The draw uses its own numpy generator, so the
     environment's random sequence (cup positions, light, gripper yaw) is unchanged.
  4. Release: open while keeping the light-press target (the last place target),
     then lift with a blend, so the press is unloaded gradually. Holding the
     measured hand position instead removed the press in one step and the wrist
     sprang up (joint 6 at 0.08 rad/s in v3, 0.32 rad/s in v2).
"""
import torch

from simulator.datagen.state_machine import cup_stacking as _official

OPEN, CLOSE = _official._GRIPPER_OPEN, _official._GRIPPER_CLOSE

# ---- tunable constants (metres, steps at 60 Hz) ----
STEP_MAX = 0.018        # official _MAX_CARTESIAN_DELTA, used far from the goal
STEP_MIN = 0.008        # floor near the goal; 3 mm left the hand short of its goal
SLOW_GAIN = 0.3         # step = SLOW_GAIN * remaining distance, between the limits
BLEND_STEPS = 15        # 0.25 s target blend at each phase change
STACK_DZ = 0.092        # blue root above pink root when stacked (measured in cup_a)
CLEARANCE = -0.003      # release target 3 mm below contact = light press (+3 mm let the cup drop and tip)
ALIGN_ABOVE = 0.03      # align over the pink cup this far above contact
GRIP_DZ_DEFAULT = 0.083 # hand above blue root while carrying, if not measured
LIFT_RISE = 0.17        # vertical lift from the grasp height (8 cm) to 25 cm above the cup
CONTACT_GOAL_DZ = 0.06  # descent goal above the cup root, below the cup top, so the palm meets it
PRESS = 0.0015          # light press below the detected contact height
SOFT_ZONE_DZ = 0.095    # from this height above the cup root the commanded height creeps down ...
CREEP_TOP = 0.0012      # ... at most this per step at SOFT_ZONE_DZ ...
SOFT_BOTTOM_DZ = 0.070  # ... ramping to CREEP_MIN at this height (just above the expected palm contact, ~6.7 cm)
CREEP_MIN = 0.0002      # 0.2 mm/step (12 mm/s) at contact
LATERAL_GAIN = 1.0      # vertical moves: xy command = (1 + gain) * xy error, before moving in z
PLACE_XY_TOL = 0.002    # place descent waits while the carried cup is further off the pink cup ...
PLACE_GATE_STEPS = 40   # ... during the first steps of the place phase only
TOUCHDOWN_DZ = 0.0015   # blue root within this of STACK_DZ above the pink root ...
SETDOWN_STILL = 0.00005 # ... and dropping less than this per step ...
SETDOWN_STEPS = 3       # ... for this many steps = cup set down
PLACE_UNDER = 0.005     # place goal this far below the resting height, so the creep always reaches it
PLACE_SOFT_TOP = 0.025  # place creep starts when the hand is this far above the resting height ...
PLACE_SOFT_BOTTOM = 0.003  # ... and reaches PLACE_CREEP_MIN per step at this height
PLACE_CREEP_TOP = 0.0004   # with the cup the arm needs >10 mm to brake: 0.8 mm/step at the zone top
PLACE_CREEP_MIN = 0.00015  # still landed at ~0.75 mm/step, so the place creep is much slower
FOLLOW = 0.13           # the hand moves ~this fraction of the command lead per step
# (the place creep is judged on the hand height and its lead is capped at creep / FOLLOW:
#  judged on the commanded height, which ran ~8 mm ahead, the cup still landed at ~0.6-0.9 mm/step)
SETTLE_STEPS = 10       # the place phase ends this many steps after set-down
STOP_SPEED = 0.00006    # hand drops less than this per step (below CREEP_MIN) ...
STOP_STEPS = 4          # ... for this many steps while still above the goal = contact
CONTACT_LAG = 0.002     # ... and the hand held this far above the creeping reference
ARRIVE_XY = 0.005       # full-speed phases end within this xy distance of the goal ...
ARRIVE_Z = 0.010        # ... and this height difference ...
ARRIVE_SPEED = 0.0005   # ... once the hand moves less than this per step ...
ARRIVE_MIN_STEPS = 10   # ... and not before this step of the phase
CONTACT_MIN_GAP = 0.005 # ... and at least this far above the descent goal
ARM_DROP = 0.01         # detection starts only after the hand dropped this far in the phase
GRASP_FALLBACK_DZ = 0.08  # grasp height if no contact was detected
OVERSHOOT_EXTRA_STEPS = 60  # phase 5 maximum is raised by this when overshoot demos are on

# (preview name, steps, target kind, z offset, gripper, slow-in, blend)
#   kind: 'blue'/'pink' = that cup + offset; 'align'/'place' = adaptive pink heights;
#         'hold' = stay at the last target; 'lift' = straight up from the lift start
#   slow-in/blend False = official full step (1.8 cm) and an immediate target, as v2
#   steps = fixed length, or the maximum for the phases in ARRIVE_PHASES
PHASES = [
    ('移到藍杯上方 20cm', 230, 'blue', 0.20, OPEN, False, False),
    ('定位下降 藍杯上方 14cm', 80, 'blue', 0.14, OPEN, False, False),
    ('下降至接觸 藍杯頂', 120, 'touch', CONTACT_GOAL_DZ, OPEN, True, False),
    ('接觸後輕壓夾取', 30, 'grasp', None, CLOSE, False, False),
    ('垂直提起', 170, 'lift', LIFT_RISE, CLOSE, False, True),
    ('移到粉紅杯上方 25cm', 250, 'pink', 0.25, CLOSE, False, True),
    ('定位下降 接觸點上方 3cm', 60, 'align', ALIGN_ABOVE, CLOSE, True, True),
    ('慢速落杯', 140, 'place', None, CLOSE, True, True),
    ('鬆開', 30, 'hold', None, OPEN, False, False),
    ('垂直抬起', 80, 'rise', 0.25, OPEN, False, True),
]
PHASE_NAMES = [p[0] for p in PHASES]
CARRY_PHASE = 5  # grip height is averaged over this phase
ARRIVE_PHASES = (0, 1, 4, 5)  # full speed, end on arrival


def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class CupStackingStateMachineV3(_official.CupStackingStateMachine):
    VERSION = 'v3'

    def __init__(self) -> None:
        super().__init__()
        self._events_dt = [p[1] for p in PHASES]
        self._over_rng = None        # overshoot demos off unless configure_overshoot() is called
        self._over_frac = 0.0
        self._over_range = (0.0, 0.0)
        self.overshoot_dx = 0.0      # this episode's overshoot along world +X (0 = none)
        self._clear()

    def configure_overshoot(self, frac: float, lo: float, hi: float, seed: int) -> None:
        """Turn on overshoot-and-return demos for a fraction of the episodes (lo..hi metres)."""
        import numpy as np
        self._over_rng = np.random.default_rng(seed)
        self._over_frac = float(frac)
        self._over_range = (float(lo), float(hi))
        self._events_dt[CARRY_PHASE] = PHASES[CARRY_PHASE][1] + OVERSHOOT_EXTRA_STEPS

    def _clear(self) -> None:
        self._hold_pos_w = None
        self._lift_anchor_w = None
        self._last_target_w = None
        self._blend_from_w = None
        self._grip_sum = None
        self._grip_n = 0
        self.grip_dz = None  # read by the diagnostics
        self._contact_z = None
        self._prev_z = None
        self._stop_n = 0
        self._touch_start_z = None
        self._min_z = None
        self._ref_z = None
        self._cup_offset_xy = None   # hand xy - carried cup xy, frozen at place start
        self._set_down_xy = None     # hand xy frozen once the blue cup sits on the pink one
        self.set_down_step = None
        self._set_down_z = None
        self._prev_blue_z = None
        self._still_n = 0
        self._place_ref_z = None
        self._prev_ee = None
        self._arrived = False
        self.phase_steps = []        # steps actually used per phase (diagnostics)
        self.contact_dz = None    # palm contact height above the cup root (diagnostics)
        self.contact_step = None
        self._over_stage = 1          # 0 = heading for the overshoot point, 1 = returning / no overshoot
        self._over_stage_start = None
        self._over_from_w = None
        self.overshoot_turn_step = None   # phase-5 step at which the return started (diagnostics)

    def reset(self) -> None:
        super().reset()
        self._clear()
        if self._over_rng is not None:
            # always draw both numbers, so later episodes do not depend on earlier outcomes
            u, d = self._over_rng.random(), self._over_rng.uniform(*self._over_range)
            self.overshoot_dx = d if u < self._over_frac else 0.0
        self._over_stage = 0 if self.overshoot_dx else 1   # no overshoot: phase 5 is a single leg, as before

    def advance(self) -> None:
        if self._episode_done:
            return
        used = self._step_count + 1
        if self._arrived:   # full-speed phase reached its goal: end it now
            self._arrived = False
            self._step_count = self._events_dt[self._event] - 1
        if self._step_count + 1 >= self._events_dt[self._event]:
            self.phase_steps.append(used)
        super().advance()

    def _goal(self, env, kind, dz):
        """Raw goal of the current phase in world coordinates."""
        if kind == 'hold':
            return self._hold_pos_w.clone()
        if kind == 'lift':  # x, y fixed where the grasp ended; z raised by dz
            goal = self._lift_anchor_w.clone()
            goal[:, 2] += dz
            return goal
        if kind == 'rise':  # x, y of the release target; z = dz above the pink cup
            goal = self._hold_pos_w.clone()
            goal[:, 2] = env.scene[_official._PINK_CUP_NAME].data.root_pos_w[:, 2] + dz
            return goal
        if kind in ('blue', 'touch', 'grasp'):
            goal = env.scene[_official._BLUE_CUP_NAME].data.root_pos_w.clone()
            if kind in ('touch', 'grasp') and self._contact_z is not None:
                goal[:, 2] = self._contact_z - PRESS      # light press below the detected contact
            else:
                goal[:, 2] += dz if kind != 'grasp' else GRASP_FALLBACK_DZ
            return goal
        goal = env.scene[_official._PINK_CUP_NAME].data.root_pos_w.clone()
        if kind == 'pink':
            goal[:, 2] += dz
            if self._over_stage == 0:
                goal[:, 0] += self.overshoot_dx   # first leg: past the pink cup along world +X
        else:  # 'align' / 'place': contact height of the carried cup + dz
            grip = self.grip_dz if self.grip_dz is not None else GRIP_DZ_DEFAULT
            goal[:, 2] += STACK_DZ + grip + (dz or 0.0)
            # aim the carried cup, not the hand, at the pink cup
            if kind == 'place' and self._cup_offset_xy is not None:
                off = self._cup_offset_xy
            else:
                off = self._ee_pos_w(env.scene['robot'])[:, :2] - env.scene[_official._BLUE_CUP_NAME].data.root_pos_w[:, :2]
            goal[:, :2] += off
            if kind == 'place':
                # resting height from the live hand-cup height, minus PLACE_UNDER
                ee = self._ee_pos_w(env.scene['robot'])
                blue = env.scene[_official._BLUE_CUP_NAME].data.root_pos_w
                pink = env.scene[_official._PINK_CUP_NAME].data.root_pos_w
                goal[:, 2] = pink[:, 2] + STACK_DZ + (ee[:, 2] - blue[:, 2]) - PLACE_UNDER
                if self._set_down_z is not None:
                    goal[:, :2] = ee[:, :2]          # no side force after set-down
                    goal[:, 2] = self._set_down_z
        return goal

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene['robot']
        num_envs, device = env.num_envs, env.device
        ee = self._ee_pos_w(robot)
        step, event = self._step_count, self._event
        _, _, kind, dz, grip, slow, blend = PHASES[event]

        if step == 0:
            if event == 0:
                self._initial_ee_pos_w = ee.clone()
            self._blend_from_w = None if self._last_target_w is None else self._last_target_w.clone()
            if kind == 'lift':
                self._lift_anchor_w = ee.clone()
            if kind == 'place':
                self._cup_offset_xy = (ee[:, :2] - env.scene[_official._BLUE_CUP_NAME].data.root_pos_w[:, :2]).clone()
            if kind == 'hold':
                # release where the hand is, so no stored force is let go with the fingers
                self._hold_pos_w = ee.clone()
            if event == CARRY_PHASE + 1 and self._grip_n:
                self.grip_dz = float(self._grip_sum / self._grip_n)

        if event == CARRY_PHASE:  # average hand-above-blue-cup height while carrying
            d = ee[:, 2] - env.scene[_official._BLUE_CUP_NAME].data.root_pos_w[:, 2]
            self._grip_sum = d.mean() if self._grip_sum is None else self._grip_sum + d.mean()
            self._grip_n += 1

        if kind == 'touch' and self._contact_z is None:
            z = float(ee[0, 2])
            if self._touch_start_z is None:
                self._touch_start_z = z
            self._min_z = z if self._min_z is None else min(self._min_z, z)
            gap = z - (float(env.scene[_official._BLUE_CUP_NAME].data.root_pos_w[0, 2]) + dz)
            armed = z < self._touch_start_z - ARM_DROP
            held_up = self._ref_z is not None and z - float(self._ref_z[0, 0]) > CONTACT_LAG
            if armed and held_up and self._prev_z is not None and self._prev_z - z < STOP_SPEED and gap > CONTACT_MIN_GAP:
                self._stop_n += 1
            else:
                self._stop_n = 0
            self._prev_z = z
            if self._stop_n >= STOP_STEPS:
                self._contact_z = self._min_z     # lowest point, not the height after any spring-back
                self.contact_step = step
                self.contact_dz = self._min_z - float(env.scene[_official._BLUE_CUP_NAME].data.root_pos_w[0, 2])

        if kind == 'place' and self._set_down_z is None:
            bz = float(env.scene[_official._BLUE_CUP_NAME].data.root_pos_w[0, 2])
            rel = bz - float(env.scene[_official._PINK_CUP_NAME].data.root_pos_w[0, 2])
            dropping = self._prev_blue_z is None or self._prev_blue_z - bz >= SETDOWN_STILL
            self._still_n = self._still_n + 1 if (rel < STACK_DZ + TOUCHDOWN_DZ and not dropping) else 0
            self._prev_blue_z = bz
            if self._still_n >= SETDOWN_STEPS:
                self._set_down_xy = ee[:, :2].clone()
                self._set_down_z = ee[:, 2].clone()      # cup resting on the pink cup, no press
                self.set_down_step = step
        if kind == 'place' and self.set_down_step is not None and step >= self.set_down_step + SETTLE_STEPS:
            self._arrived = True

        raw = self._goal(env, kind, dz)
        leg_start = self._over_stage_start if (kind == 'pink' and self._over_stage_start is not None) else 0
        if event in ARRIVE_PHASES and step - leg_start >= ARRIVE_MIN_STEPS and self._prev_ee is not None:
            near = (float(torch.linalg.norm(raw[0, :2] - ee[0, :2])) < ARRIVE_XY
                    and abs(float(raw[0, 2] - ee[0, 2])) < ARRIVE_Z)
            still = float(torch.linalg.norm(ee[0] - self._prev_ee[0])) < ARRIVE_SPEED
            if kind == 'pink' and self._over_stage == 0 and near and still:
                # reached the overshoot point: return to the pink cup within this phase
                self._over_stage = 1
                self._over_stage_start = step
                self.overshoot_turn_step = step
                self._over_from_w = self._last_target_w.clone()
                raw = self._goal(env, kind, dz)
                self._arrived = False
            else:
                self._arrived = near and still
        self._prev_ee = ee.clone()
        goal = raw
        if blend and self._blend_from_w is not None and step < BLEND_STEPS:
            s = _smoothstep((step + 1) / BLEND_STEPS)
            goal = (1.0 - s) * self._blend_from_w + s * goal
        if kind == 'pink' and self._over_from_w is not None and step - self._over_stage_start < BLEND_STEPS:
            s = _smoothstep((step - self._over_stage_start + 1) / BLEND_STEPS)
            goal = (1.0 - s) * self._over_from_w + s * goal
        self._last_target_w = goal.clone()

        # Slow-in: the step limit shrinks with the distance to this phase's final goal
        # (not to the interpolated/blended target, which would make the hand lag behind).
        err = goal - ee
        dist = torch.linalg.norm(err, dim=-1, keepdim=True).clamp_min(1e-6)
        remaining = torch.linalg.norm(raw - ee, dim=-1, keepdim=True)
        limit = torch.clamp(SLOW_GAIN * remaining, STEP_MIN, STEP_MAX) if slow else torch.full_like(remaining, STEP_MAX)
        target = ee + err * torch.clamp(limit / dist, max=1.0)
        if kind in ('lift', 'rise', 'align', 'place'):
            # xy correction first (amplified), the remaining step budget moves in z
            gain = 0.0 if (kind == 'place' and self._set_down_xy is not None) else LATERAL_GAIN
            lat = err[:, :2] * (1.0 + gain)
            lat_n = torch.linalg.norm(lat, dim=-1, keepdim=True).clamp_min(1e-9)
            lat = lat * torch.clamp(STEP_MAX / lat_n, max=1.0)
            room = torch.sqrt(torch.clamp(STEP_MAX**2 - (lat**2).sum(-1, keepdim=True), min=0.0))
            room = torch.minimum(room, limit)   # slow-in still applies in z
            dz_err = err[:, 2:3]
            if kind == 'place' and step < PLACE_GATE_STEPS:
                pink = env.scene[_official._PINK_CUP_NAME].data.root_pos_w
                cup_err = torch.linalg.norm(env.scene[_official._BLUE_CUP_NAME].data.root_pos_w[:, :2] - pink[:, :2], dim=-1, keepdim=True)
                dz_err = torch.where(cup_err > PLACE_XY_TOL, torch.zeros_like(dz_err), dz_err)  # wait until aligned
            up = torch.maximum(torch.minimum(dz_err, room), -room)
            target = ee + torch.cat([lat, up], dim=-1)
        if kind == 'place':
            if self._set_down_z is not None:
                target = torch.cat([ee[:, :2], self._set_down_z.unsqueeze(-1)], dim=-1)
            else:
                # creeping place height near the resting height
                blue_z = env.scene[_official._BLUE_CUP_NAME].data.root_pos_w[:, 2:3]
                rest = env.scene[_official._PINK_CUP_NAME].data.root_pos_w[:, 2:3] + STACK_DZ + (ee[:, 2:3] - blue_z)
                if self._place_ref_z is None:
                    self._place_ref_z = ee[:, 2:3].clone()
                h = ee[:, 2:3] - rest
                frac = torch.clamp((h - PLACE_SOFT_BOTTOM) / (PLACE_SOFT_TOP - PLACE_SOFT_BOTTOM), 0.0, 1.0)
                creep = torch.where(h < PLACE_SOFT_TOP, PLACE_CREEP_MIN + frac * (PLACE_CREEP_TOP - PLACE_CREEP_MIN), torch.full_like(h, STEP_MAX))
                lead_floor = torch.where(h < PLACE_SOFT_TOP, ee[:, 2:3] - creep / FOLLOW, torch.full_like(h, -1e9))
                z = torch.maximum(torch.maximum(target[:, 2:3], self._place_ref_z - creep), lead_floor)
                self._place_ref_z = z.clone()
                target = torch.cat([target[:, :2], z], dim=-1)
        if kind == 'touch' and self._contact_z is None:
            # creeping reference height: falls at most CREEP per step, so a fast hand is braked
            blue_z = env.scene[_official._BLUE_CUP_NAME].data.root_pos_w[:, 2:3]
            if self._ref_z is None:
                self._ref_z = ee[:, 2:3].clone()
            h = self._ref_z - blue_z
            frac = torch.clamp((h - SOFT_BOTTOM_DZ) / (SOFT_ZONE_DZ - SOFT_BOTTOM_DZ), 0.0, 1.0)
            creep = torch.where(h < SOFT_ZONE_DZ, CREEP_MIN + frac * (CREEP_TOP - CREEP_MIN), torch.full_like(h, STEP_MAX))
            z = torch.maximum(target[:, 2:3], self._ref_z - creep)
            self._ref_z = z.clone()
            target = torch.cat([target[:, :2], z], dim=-1)

        quat = self._gripper_down_quat_w(robot, num_envs, device, robot.data.root_quat_w.dtype)
        gripper_cmd = _official._constant_gripper(num_envs, device, grip)
        return self._joint_position_franka_action(env, target, quat, gripper_cmd)
