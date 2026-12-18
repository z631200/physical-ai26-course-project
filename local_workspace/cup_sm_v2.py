"""Cup Stacking state machine v2 (A' experiment), built on the official one.

The official file packages/simulator/.../state_machine/cup_stacking.py is not
edited: this subclass only changes the waypoint list and phase lengths. IK,
step clamping, gripper orientation, success check and setup are inherited.

Changes against the official seven phases (motivated by diagnostics/cup_a.jsonl):
  * hover 20 cm instead of 15 cm above the blue cup;
  * new 1 s "align" phase to 14 cm above the blue cup, so the hand is centred
    before the final descent (empty grasps closed with the hand ~9.7 cm high);
  * new 1 s "align" phase to 20 cm above the pink cup before placing
    (falls released with the blue cup ~1.3 cm off in x);
  * place 80 steps to 16 cm above the pink cup (about contact height) instead of
    40 steps to an unreachable 9 cm;
  * release split: open in place for 30 steps, then lift.
"""
import torch

from simulator.datagen.state_machine import cup_stacking as _official

GRIPPER_OPEN = _official._GRIPPER_OPEN
GRIPPER_CLOSE = _official._GRIPPER_CLOSE

# (name shown in the preview, steps, reference cup, z offset in m or None, gripper)
PHASES = [
    ('移到藍杯上方 20cm', 160, 'blue', 0.20, GRIPPER_OPEN),   # interpolated from the start pose
    ('定位下降 藍杯上方 14cm', 60, 'blue', 0.14, GRIPPER_OPEN),
    ('下降 藍杯上方 8cm', 80, 'blue', 0.08, GRIPPER_OPEN),
    ('夾取', 20, 'blue', 0.0, GRIPPER_CLOSE),
    ('提起', 100, 'blue', 0.25, GRIPPER_CLOSE),
    ('移到粉紅杯上方 25cm', 120, 'pink', 0.25, GRIPPER_CLOSE),
    ('定位下降 粉紅杯上方 20cm', 60, 'pink', 0.20, GRIPPER_CLOSE),
    ('放置 粉紅杯上方 16cm', 80, 'pink', 0.16, GRIPPER_CLOSE),
    ('原地鬆開', 30, 'hold', None, GRIPPER_OPEN),
    ('抬起', 80, 'pink', 0.25, GRIPPER_OPEN),
]
PHASE_NAMES = [p[0] for p in PHASES]


class CupStackingStateMachineV2(_official.CupStackingStateMachine):
    VERSION = 'v2'

    def __init__(self) -> None:
        super().__init__()
        self._events_dt = [p[1] for p in PHASES]
        self._hold_pos_w = None

    def reset(self) -> None:
        super().reset()
        self._hold_pos_w = None

    def get_action(self, env) -> torch.Tensor:
        robot = env.scene['robot']
        num_envs, device = env.num_envs, env.device
        if self._step_count == 0 and self._event == 0:
            self._initial_ee_pos_w = self._ee_pos_w(robot).clone()
        _, _, ref, dz, grip = PHASES[self._event]
        target_quat_w = self._gripper_down_quat_w(robot, num_envs, device, robot.data.root_quat_w.dtype)
        if ref == 'hold':
            if self._step_count == 0 or self._hold_pos_w is None:
                self._hold_pos_w = self._ee_pos_w(robot).clone()
            target_pos_w = self._hold_pos_w.clone()
        else:
            name = _official._BLUE_CUP_NAME if ref == 'blue' else _official._PINK_CUP_NAME
            target_pos_w = env.scene[name].data.root_pos_w.clone()
            target_pos_w[:, 2] += dz
            if self._event == 0 and self._initial_ee_pos_w is not None:
                alpha = min(self._step_count / max(self._events_dt[0] - 1, 1), 1.0)
                target_pos_w = (1.0 - alpha) * self._initial_ee_pos_w + alpha * target_pos_w
        gripper_cmd = _official._constant_gripper(num_envs, device, grip)
        return self._joint_position_franka_action(env, target_pos_w, target_quat_w, gripper_cmd)
