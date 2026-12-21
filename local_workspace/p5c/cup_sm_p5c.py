"""C1 forward recovery. Fixed one-based V5 index independent of saved count."""
import torch
from cup_sm_v5 import CupStackingStateMachineV5, MAX_PHASE_STEPS

PAUSE = 10  # extra stationary commands at the displaced waypoint


def offset_mm(start_index):
    if type(start_index) is not int or not 1 <= start_index <= 50:
        raise ValueError('expected fixed V5 start index 1..50')
    return {1: 25, 6: 40}.get(start_index % 10, 0)


class CupStackingStateMachineP5C(CupStackingStateMachineV5):
    VERSION = 'p5c'

    def __init__(self, start_index):
        self.start_index = start_index
        self.shift_mm = offset_mm(start_index)
        super().__init__()

    def reset_for_start(self, start_index):
        # Official setup() advances physics. Retain the initial calibration across resets.
        self.shift_mm = offset_mm(start_index)
        self.start_index = start_index
        self.reset()

    def _clear(self):
        super()._clear()
        self.waypoints = ()
        self.arrivals = []

    def _phase_goal(self, env, kind, ee):
        if kind != 'carry' or not self.shift_mm:
            return super()._phase_goal(env, kind, ee)
        if self._step_count == 0:
            goal = super()._phase_goal(env, kind, ee)
            delta = goal[:, :2] - self._ref[:, :2]
            length = torch.linalg.vector_norm(delta)
            if env.num_envs != 1 or not 0.02 < float(length) < float('inf'):
                raise ValueError('C1 needs one environment and a defined carry direction')
            displaced = goal.clone()
            displaced[:, :2] += delta / length * (self.shift_mm / 1000)
            self.waypoints = (displaced, goal)
        index = len(self.arrivals) - int(self._reached is not None)
        return self.waypoints[index]

    def get_action(self, env):
        action = super().get_action(env)
        if self._event == 4 and self.shift_mm:
            # V5 schedules phase end on arrival. Only the final return may end carry.
            if self._reached == self._step_count:
                if self._events_dt[4] > MAX_PHASE_STEPS:
                    raise RuntimeError('C1 carry exceeds phase budget')
                self.arrivals.append(self._step_count)
            if len(self.arrivals) < 2:
                self._events_dt[4] = MAX_PHASE_STEPS
                if self._reached is not None and self._step_count == self._reached + PAUSE:
                    self._reached = None
                if self._step_count + 1 >= MAX_PHASE_STEPS:
                    raise RuntimeError('C1 return incomplete')
        return action
