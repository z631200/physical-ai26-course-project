"""V6: V5 constant-speed motions, without fixed holds, plus recovery demonstrations.

Motions are those of V5 (cup_sm_v5.py): the commanded reference travels straight lines at FAST
(horizontal) or SLOW (vertical) per step and stops on its goal.

Changes from V5, after its ACT model stalled in static holds (h20) and overshot the pink cup
without recovering (all horizons):
  * No fixed holds. Each phase ends on an observable state, so the demonstrations have no long
    stretches of identical frames whose next action depends only on elapsed time:
      - fast moves end once the hand is within SETTLE_XY of the goal and still (it sways after a stop)
      - the descent ends once the hand reached the grasp height; closing starts at once
      - the grasp ends once the finger width stopped changing (+ GRIP_EXTRA steps)
      - the place ends once the hand stopped dropping (the cup sits on the pink cup)
      - the release ends once the fingers are open (+ OPEN_EXTRA steps)
  * Recovery demonstrations (configure_recovery, own random generator): in a fraction of the episodes
      - the hand first goes BLUE_EXC_RANGE off the blue cup, then back above it before descending
      - the carry first goes PINK_EXC_RANGE past the pink cup (within PINK_EXC_ANGLE of the travel
        direction), then back over it before placing
    The return phases always exist (zero length without an excursion), so phase indices are fixed.
"""
import math

import numpy as np
import torch

from simulator.datagen.state_machine import cup_stacking as _official

OPEN, CLOSE = _official._GRIPPER_OPEN, _official._GRIPPER_CLOSE
BLUE, PINK = _official._BLUE_CUP_NAME, _official._PINK_CUP_NAME

# ---- motions (as V5) ----
FAST = 0.0018          # horizontal reference speed (~80 % of the arm's limit)
SLOW = 0.0010          # vertical reference speed
TRAVEL_DZ = 0.20       # hand height above the cup roots for the horizontal moves
GRASP_DZ = 0.068       # hand height above the blue root when closing
STACK_DZ = 0.092       # blue root above the pink root when stacked
PLACE_PRESS = 0.003    # place goal this far below the resting height
RETREAT_DZ = 0.08
# ---- state-based phase ends ----
SETTLE_XY = 0.003      # fast moves end within this xy distance of the goal ...
SETTLE_SPEED = 0.0003  # ... with the hand moving less than this per step ...
SETTLE_N = 3           # ... for this many steps
ARRIVE_Z = 0.002       # vertical moves end within this height of the goal
PLACED_SPEED = 0.0001  # place ends when the hand drops less than this per step ...
PLACED_N = 3           # ... for this many steps
GRIP_STILL = 0.0002    # grasp ends when the finger width changes less than this per step ...
GRIP_N = 2             # ... for this many steps ...
GRIP_EXTRA = 4         # ... plus this many steps
OPEN_WIDTH = 0.077     # release ends when the fingers are this far apart ...
OPEN_EXTRA = 2         # ... plus this many steps
MAX_PHASE_STEPS = 400  # safety cap per phase
# ---- recovery demonstrations ----
BLUE_EXC_RANGE = (0.015, 0.04)
PINK_EXC_RANGE = (0.03, 0.10)
PINK_EXC_ANGLE = math.pi / 2   # excursion direction within +-this of the carry direction
STEP_BUDGET = 1100     # excursions are shortened so the planned episode stays below this
TAIL_STEPS = 260       # planned steps after the carry: two settles, place, release, retreat
MIN_EXC = 0.01         # shorter excursions are dropped

# name, motion, gripper
PHASES = [
    ('1 快速移到藍杯上方', 'above_blue', OPEN),
    ('2 回正到藍杯上方', 'blue_return', OPEN),
    ('3 垂直下降', 'descend', OPEN),
    ('4 夾緊', 'grasp', CLOSE),
    ('5 垂直提起', 'lift', CLOSE),
    ('6 快速水平搬運', 'carry', CLOSE),
    ('7 回正到粉紅杯上方', 'pink_return', CLOSE),
    ('8 垂直放置', 'place', CLOSE),
    ('9 鬆開', 'release', OPEN),
    ('10 垂直撤離', 'retreat', OPEN),
]
PHASE_NAMES = [p[0] for p in PHASES]
SPEED = dict(above_blue=FAST, blue_return=FAST, carry=FAST, pink_return=FAST,
             descend=SLOW, lift=SLOW, place=SLOW, retreat=SLOW, grasp=0.0, release=0.0)
SETTLE_KINDS = ('above_blue', 'blue_return', 'carry', 'pink_return')


class CupStackingStateMachineV6(_official.CupStackingStateMachine):
    VERSION = 'v6'

    def __init__(self):
        super().__init__()
        self._rng = None
        self._frac = 0.0
        self._finger_ids = None
        self._clear()

    def configure_recovery(self, frac: float, seed: int) -> None:
        """Recovery excursions in `frac` of the episodes, drawn from their own generator."""
        self._rng = np.random.default_rng(seed)
        self._frac = float(frac)

    def _clear(self) -> None:
        self._events_dt = [MAX_PHASE_STEPS] * len(PHASES)
        self._ref = None
        self._goal_w = None
        self._reached = None
        self._offset_xy = None
        self._prev_ee = None
        self._prev_w = None
        self._n = 0
        self._blue_exc = None        # planned blue excursion, xy (m)
        self._pink_exc = None        # planned pink excursion: (length, angle offset) before budgeting
        self.perturb = {}            # excursions actually used (diagnostics)
        self.grip_dz = None
        self.phase_steps = []
        self.reach_steps = []
        self.capped = []
        self.log = []                # per step: total, phase, ref xyz, hand xyz, blue xyz, pink xyz, width
        self._total = 0

    def reset(self):
        super().reset()
        self._clear()
        if self._rng is not None:
            u_b, u_p = self._rng.random(2)
            r_b, a_b = self._rng.uniform(*BLUE_EXC_RANGE), self._rng.uniform(-math.pi, math.pi)
            r_p, a_p = self._rng.uniform(*PINK_EXC_RANGE), self._rng.uniform(-PINK_EXC_ANGLE, PINK_EXC_ANGLE)
            if u_b < self._frac:
                self._blue_exc = (r_b * math.cos(a_b), r_b * math.sin(a_b))
            if u_p < self._frac:
                self._pink_exc = (r_p, a_p)

    def advance(self) -> None:
        if self._episode_done:
            return
        if self._step_count + 1 >= self._events_dt[self._event]:
            self.phase_steps.append(self._step_count + 1)
            self.reach_steps.append(self._reached)
            if self._reached is None:
                self.capped.append(self._event)
            self._reached = None
            self._n = 0
        self._total += 1
        super().advance()

    def _width(self, robot) -> float:
        if self._finger_ids is None:
            names = list(robot.data.joint_names)
            self._finger_ids = [names.index('panda_finger_joint1'), names.index('panda_finger_joint2')]
        return float(robot.data.joint_pos[0, self._finger_ids].sum())

    def _pink_target_xy(self, pink):
        return pink[:, :2] + self._offset_xy

    def _phase_goal(self, env, kind, ee):
        blue = env.scene[BLUE].data.root_pos_w
        pink = env.scene[PINK].data.root_pos_w
        if kind == 'above_blue':     # live goal: the cups settle during the first steps
            goal = blue.clone()
            goal[:, 2] += TRAVEL_DZ
            if self._blue_exc is not None:
                goal[:, 0] += self._blue_exc[0]
                goal[:, 1] += self._blue_exc[1]
            return goal
        if self._step_count != 0:
            return self._goal_w
        goal = self._ref.clone()
        if kind == 'blue_return':
            goal[:, :2] = blue[:, :2]
        elif kind == 'descend':
            goal[:, 2] = blue[:, 2] + GRASP_DZ
        elif kind == 'lift':
            goal[:, 2] = blue[:, 2] + TRAVEL_DZ
        elif kind == 'carry':
            self._offset_xy = (ee[:, :2] - blue[:, :2]).clone()
            target = self._pink_target_xy(pink)
            goal[:, :2] = target
            if self._pink_exc is not None:
                d = (target - self._ref[:, :2])[0]
                dist = float(torch.linalg.norm(d))
                r, da = self._pink_exc
                # keep the planned episode within the step budget (out and back = 2 r)
                room = (STEP_BUDGET - self._total - TAIL_STEPS - dist / FAST) * FAST / 2
                r = min(r, room)
                if r >= MIN_EXC and dist > 1e-6:
                    a = math.atan2(float(d[1]), float(d[0])) + da
                    goal[:, 0] += r * math.cos(a)
                    goal[:, 1] += r * math.sin(a)
                    self.perturb['pink'] = [round(r * math.cos(a), 4), round(r * math.sin(a), 4)]
        elif kind == 'pink_return':
            goal[:, :2] = self._pink_target_xy(pink)
        elif kind == 'place':
            self.grip_dz = float(ee[0, 2] - blue[0, 2])
            goal[:, 2] = pink[:, 2] + STACK_DZ + (ee[:, 2] - blue[:, 2]) - PLACE_PRESS
        elif kind == 'retreat':
            goal[:, 2] += RETREAT_DZ
        return goal

    def _end_phase(self, extra: int = 0) -> None:
        self._events_dt[self._event] = self._step_count + 1 + extra

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene['robot']
        ee = self._ee_pos_w(robot)
        step, event = self._step_count, self._event
        _, kind, grip = PHASES[event]
        width = self._width(robot)
        if self._ref is None:
            self._initial_ee_pos_w = ee.clone()
            self._ref = ee.clone()
            if self._blue_exc is not None:
                self.perturb['blue'] = [round(v, 4) for v in self._blue_exc]

        self._goal_w = self._phase_goal(env, kind, ee)
        err = self._goal_w - self._ref
        dist = torch.linalg.norm(err, dim=-1, keepdim=True)
        speed = SPEED[kind]
        if speed > 0:
            self._ref = self._ref + err * torch.clamp(speed / dist.clamp_min(1e-9), max=1.0)
        if self._reached is None and float(dist.max()) <= max(speed, 1e-9):
            self._reached = step

        # state-based end of the phase, checked once the reference stands on its goal
        moved = None if self._prev_ee is None else float(torch.linalg.norm(ee[0] - self._prev_ee[0]))
        if self._reached is not None and self._events_dt[event] == MAX_PHASE_STEPS:
            if kind in SETTLE_KINDS:
                near = float(torch.linalg.norm(ee[0, :2] - self._goal_w[0, :2])) < SETTLE_XY
                self._n = self._n + 1 if (near and moved is not None and moved < SETTLE_SPEED) else 0
                if self._n >= SETTLE_N:
                    self._end_phase()
            elif kind in ('descend', 'lift'):
                if abs(float(ee[0, 2] - self._goal_w[0, 2])) < ARRIVE_Z:
                    self._end_phase()
            elif kind == 'grasp':
                still = self._prev_w is not None and abs(width - self._prev_w) < GRIP_STILL
                self._n = self._n + 1 if (step >= 2 and still) else 0
                if self._n >= GRIP_N:
                    self._end_phase(GRIP_EXTRA)
            elif kind == 'place':
                drop = None if self._prev_ee is None else float(self._prev_ee[0, 2] - ee[0, 2])
                self._n = self._n + 1 if (drop is not None and drop < PLACED_SPEED) else 0
                if self._n >= PLACED_N:
                    self._end_phase()
            elif kind == 'release':
                if width > OPEN_WIDTH:
                    self._end_phase(OPEN_EXTRA)
            elif kind == 'retreat':
                self._end_phase()
        self._prev_ee = ee.clone()
        self._prev_w = width

        blue = env.scene[BLUE].data.root_pos_w
        pink = env.scene[PINK].data.root_pos_w
        r = lambda t: [round(float(v), 5) for v in t[0]]
        self.log.append([self._total, event] + r(self._ref) + r(ee) + r(blue) + r(pink) + [round(width, 5)])

        quat = self._gripper_down_quat_w(robot, env.num_envs, env.device, robot.data.root_quat_w.dtype)
        gripper_cmd = _official._constant_gripper(env.num_envs, env.device, grip)
        return self._joint_position_franka_action(env, self._ref, quat, gripper_cmd)
