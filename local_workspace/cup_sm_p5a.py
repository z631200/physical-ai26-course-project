"""P5-A. V5 except for the V7.8-C2 carry. One official clock and one IK solver."""
import math
import cup_sm_v5 as v5
import cup_sm_v7 as v7
from cup_export_rule import PLACE_START_MAX_MM

PHASE_NAMES = list(v5.PHASE_NAMES)
PHASE_NAMES[4] = '5 S型水平搬運與 C2 停穩'
CARRY = dict(carry_acc=30, carry_dec=150, brake_steps=4, lat_fb=True, cmd_check='fix',
             along_fb=True, along_ki=0.10, hold_retreat=True, along_damp=True,
             along_aw=True, along_tail=True, along_tail_steps=12, along_tail_ki=0.03,
             settle_mode='c2')


class CupStackingStateMachineP5A(v7.CupStackingStateMachineV7):
    VERSION = 'p5a'
    EXPECTED_MOVES = ('carry',)

    def __init__(self, *, hybrid=True, tail_guard=False):
        self.hybrid = hybrid  # False is for the offline V5 equivalence test only.
        self.tail_guard = tail_guard
        super().__init__()
        self.configure(**CARRY)

    def _clear(self):
        super()._clear()
        self.commands = []  # total, event, actual IK target xyz (world), gripper command
        self._last_target = None
        self.tail_releases = []

    def config_summary(self):
        carry = super().config_summary()
        del carry['above_blue']  # V5 owns phase 1
        cfg = dict(base='v5', carry_event=4, controller=carry if self.hybrid else None,
                   save_rule='eval', handoff='last IK target')
        if self.tail_guard:
            cfg['tail_guard'] = dict(version=1, remaining_mm=self.along_params['rate'] * 1000,
                                     vh_mm=v7.SETTLE_VH * 1000, xy_mm=v7.SETTLE_XY * 1000,
                                     step_mm=v7.SETTLE_SPEED * 1000, require_pullback=True, require_saturation=True)
        return cfg

    def _release_guard(self, move, hand, prev, remaining, speed):
        # Only consume one ordinary S-curve sample. No snapping to goal or early C2 credit.
        left = math.dist(move.ref(), move.goal)
        if not (move.holds and move.k >= move.dec_start and remaining <= 0
                and 0 < speed <= v7.SETTLE_VH and left <= self.along_params['rate']
                and self._along is not None and self._along.a >= left
                and self._along.max_a >= self._along.a_max
                and self._along.a >= self._along.a_max - self.along_params['rate']):
            return False
        xy, step = math.dist(hand[:2], move.goal[:2]), math.dist(hand, prev)
        if not (xy < v7.SETTLE_XY and step < v7.SETTLE_SPEED):
            return False
        self.tail_releases.append(dict(carry_step=move.steps_taken, k=move.k, left_mm=1000*left,
                                       hand_past_mm=-1000*remaining, speed_mm=1000*speed,
                                       xy_mm=1000*xy, step_mm=1000*step, pullback_mm=1000*self._along.a,
                                       peak_pullback_mm=1000*self._along.max_a))
        return True

    def _joint_position_franka_action(self, env, target_pos_w, target_quat_w, gripper_cmd):
        self._last_target = target_pos_w.clone()
        self.commands.append([self._total, self._event, *target_pos_w[0].tolist(), float(gripper_cmd[0, 0])])
        return super()._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)

    def _phase_goal(self, env, kind, ee):
        if self.hybrid and self._event == 4:
            return super()._phase_goal(env, kind, ee)
        return v5.CupStackingStateMachineV5._phase_goal(self, env, kind, ee)

    def get_action(self, env):
        if self.hybrid and self._event == 4:
            action = super().get_action(env)
            if self.tail_guard and self._step_count == 0:
                # A prior hold is required, so the first sample always uses the legacy guard.
                self._move.release_guard = self._release_guard
            return action
        if self._ref is None:
            self.light = self._read_light(env)
        handoff = self.hybrid and self._event == 5 and self._step_count == 0
        if handoff:
            # The nominal S-curve doesn't include the feedback or float correction.
            # V5 freezes the actual terminal target in xy and computes its own z.
            nominal = self._ref[0].tolist()
            self._ref = self._last_target.clone()

        action = v5.CupStackingStateMachineV5.get_action(self, env)
        if self._reached is not None:
            self._ended_by = 'v5 hold'
        robot = env.scene['robot']
        self._prev_ee = self._ee_pos_w(robot).clone()
        self._prev_w = self._width(robot)
        self.log[-1].append(round(self._prev_w, 5))
        self._last_action = (self._total, self._event, self._ref[0].tolist())
        if handoff and self._mon_open is not None:
            # Include the first reading after the final carry step, as in V7.
            mon, event = self._mon_open
            hand = self._prev_ee[0].tolist()
            mon.update(nominal, hand)
            self._close_monitor(mon, event)
            self._close_cmd_monitor(self.commands[-1][2:5], hand)
            self._mon_open = None
        return action

    def diagnostics(self):
        """All V7 warnings and the P2 place threshold are observations only."""
        warnings = self.finish_checks()
        xy = self.segments.get('5', {}).get('cups_xy_at_place_start_mm')
        return dict(ik_log=self.commands, carry_warnings=warnings,
                    **({'tail_releases': self.tail_releases} if self.tail_guard else {}),
                    carry_offset_xy=None if self._offset_xy is None else self._offset_xy[0].tolist(),
                    place_start_xy_mm=xy, place_over_3mm=None if xy is None else xy > PLACE_START_MAX_MM)
