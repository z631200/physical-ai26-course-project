"""V4-Simple. Seven phases, continuous descents and release before retreat.
Shares V3 contact and set-down limits. No intentional overshoot.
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

RELEASE_STEPS = 26
PHASES = [
    ('1 移至藍杯上方', 230, 'blue', 0.18, OPEN, False, False),
    ('2 連續下降至接觸', 165, 'touch', CONTACT_GOAL_DZ, OPEN, True, False),
    ('3 夾取', 30, 'grasp', None, CLOSE, False, False),
    ('4 垂直提起', 170, 'lift', LIFT_RISE, CLOSE, False, True),
    ('5 水平搬運並停止', 250, 'pink', None, CLOSE, False, True),
    ('6 垂直下降放置', 195, 'place', None, CLOSE, True, True),
    ('7 鬆開並撤離', RELEASE_STEPS + 60, 'release', None, OPEN, False, False),
]
PHASE_NAMES = [p[0] for p in PHASES]
ARRIVE_PHASES = (0, 3, 4)

def _smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class CupStackingStateMachineV4(_official.CupStackingStateMachine):
    VERSION = 'v4'

    def __init__(self):
        super().__init__()
        self._events_dt = [p[1] for p in PHASES]
        self._clear()

    def _clear(self) -> None:
        self._hold_pos_w = None
        self._lift_anchor_w = None
        self._last_target_w = None
        self._blend_from_w = None
        self._carry_z = None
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

    def reset(self):
        super().reset()
        self._clear()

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
        if kind == 'release':
            goal = self._hold_pos_w.clone()
            # Keep the fingers still until open, then ease into the retreat.
            goal[:, 2] += 0.085 * _smoothstep((self._step_count - RELEASE_STEPS + 1) / BLEND_STEPS)
            return goal
        if kind == 'lift':  # x, y fixed where the grasp ended; z raised by dz
            goal = self._lift_anchor_w.clone()
            goal[:, 2] += dz
            return goal
        if kind in ('blue', 'touch', 'grasp'):
            goal = env.scene[_official._BLUE_CUP_NAME].data.root_pos_w.clone()
            if kind in ('touch', 'grasp') and self._contact_z is not None:
                goal[:, 2] = self._contact_z - PRESS      # light press below the detected contact
            else:
                goal[:, 2] += dz if kind != 'grasp' else GRASP_FALLBACK_DZ
            return goal
        goal = env.scene[_official._PINK_CUP_NAME].data.root_pos_w.clone()
        ee = self._ee_pos_w(env.scene['robot'])
        blue = env.scene[_official._BLUE_CUP_NAME].data.root_pos_w
        goal[:, :2] += self._cup_offset_xy
        if kind == 'pink':
            goal[:, 2] = self._carry_z
        elif self._set_down_z is None:
            goal[:, 2] += STACK_DZ + (ee[:, 2] - blue[:, 2]) - PLACE_UNDER
        else:
            goal[:, :2] = ee[:, :2]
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
            if kind in ('pink', 'place'):
                self._carry_z = ee[:, 2].clone()
                self._cup_offset_xy = (ee[:, :2] - env.scene[_official._BLUE_CUP_NAME].data.root_pos_w[:, :2]).clone()
            if kind == 'release':
                self._hold_pos_w = ee.clone()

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

        if kind == 'touch' and self.contact_step is not None and step >= self.contact_step + 5:
            self._arrived = True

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
        if event in ARRIVE_PHASES and step >= ARRIVE_MIN_STEPS and self._prev_ee is not None:
            near = (float(torch.linalg.norm(raw[0, :2] - ee[0, :2])) < ARRIVE_XY
                    and abs(float(raw[0, 2] - ee[0, 2])) < ARRIVE_Z)
            still = float(torch.linalg.norm(ee[0] - self._prev_ee[0])) < ARRIVE_SPEED
            self._arrived = near and still
        self._prev_ee = ee.clone()
        goal = raw
        if blend and self._blend_from_w is not None and step < BLEND_STEPS:
            s = _smoothstep((step + 1) / BLEND_STEPS)
            goal = (1.0 - s) * self._blend_from_w + s * goal
        self._last_target_w = goal.clone()

        # Slow-in: the step limit shrinks with the distance to this phase's final goal
        # (not to the interpolated/blended target, which would make the hand lag behind).
        err = goal - ee
        dist = torch.linalg.norm(err, dim=-1, keepdim=True).clamp_min(1e-6)
        remaining = torch.linalg.norm(raw - ee, dim=-1, keepdim=True)
        limit = torch.clamp(SLOW_GAIN * remaining, STEP_MIN, STEP_MAX) if slow else torch.full_like(remaining, STEP_MAX)
        target = ee + err * torch.clamp(limit / dist, max=1.0)
        if kind in ('lift', 'release', 'touch', 'place'):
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
