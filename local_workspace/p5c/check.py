"""CPU only. Use V5 initial positions in the existing toy environment."""

# ruff: noqa: E402  # resolve the local course and offline modules before importing
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / 'p5c'), str(root), str(root / 'offline-checks')]
import v7_check

v7_check._install_stub()
import torch
from cup_sm_v5 import CupStackingStateMachineV5, FAST, CLOSE
from cup_sm_p5c import CupStackingStateMachineP5C, offset_mm, PAUSE


def run(sm, start):
    env = v7_check.StubEnv(start['blue'], start['pink'], start['hand'], dtype=torch.float32)
    actions = []
    while not sm.is_episode_done and len(actions) < 1200:
        action = sm.get_action(env)
        actions.append(action[0])
        env.step(action)
        sm.advance()
    assert sm.is_episode_done and not sm.capped and len(sm.phase_steps) == 8
    return torch.stack(actions)


def check():
    if not __debug__:
        raise RuntimeError('assertions required')
    torch.set_num_threads(1)
    for bad in (0, 51, True, 1.5):
        try:
            offset_mm(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    with (root / 'diagnostics/cup_v5_eval.jsonl').open() as f:
        assert json.loads(next(f))['seed'] == 505
        records = [json.loads(line) for line in f]
    assert len(records) == 50
    counts = Counter()
    longest = 0
    sm = CupStackingStateMachineP5C(1)
    for i, row in enumerate(records, 1):
        assert row['attempt'] == row['saved_total'] == i and row['saved_this']
        base = CupStackingStateMachineV5()
        sm.reset_for_start(i)
        assert sm.shift_mm == {1: 25, 6: 40}.get(i % 10, 0)
        a = run(base, row['start'])
        b = run(sm, row['start'])
        longest = max(longest, len(b))
        counts[sm.shift_mm] += 1
        if not sm.shift_mm:
            assert torch.equal(a, b) and base.log == sm.log
            continue
        begin = sum(sm.phase_steps[:4])
        end = begin + sm.phase_steps[4]
        u, v = sm.arrivals
        assert v - u == PAUSE + math.ceil(sm.shift_mm / (FAST * 1000))
        assert torch.equal(a[:begin], b[:begin])
        carry = b[begin:end]
        direction = carry[v, :2] - b[begin - 1, :2]
        axis = direction / direction.norm()
        along = (carry[:, :2] - carry[v, :2]) @ axis
        assert abs(float(along[u]) * 1000 - sm.shift_mm) < 0.005
        assert along[: u + 1].diff().min() > 0 and along[u + PAUSE : v + 1].diff().max() < 0
        assert torch.all(carry[:, 2] == carry[0, 2]) and torch.all(carry[:, 3] == CLOSE)
        assert carry[:, :2].diff(dim=0).norm(dim=1).max() <= FAST + 2e-6
        assert torch.all(carry[u : u + PAUSE + 1] == carry[u])
        assert len(carry) == v + 41 and torch.all(carry[v:] == carry[v])
        assert torch.equal(carry[v], a[begin + base.reach_steps[4]])
        assert torch.all(b[end:, :2] == carry[v, :2])
        assert sm.phase_steps[:4] == base.phase_steps[:4]
        print(i, sm.shift_mm, 'extra steps', len(b) - len(a), 'total', len(b))
        sm.reset()
        assert not sm.waypoints and not sm.arrivals and sm.start_index == i
    assert counts == {0: 40, 25: 5, 40: 5}
    # Fail closed if the direction is ambiguous or the return cannot finish.
    for dist, error in ((0.005, ValueError), (0.56, RuntimeError), (0.9, RuntimeError)):
        sm.reset_for_start(6)
        try:
            run(sm, dict(blue=[0.0, 0.0, 1.0], pink=[dist, 0.0, 1.0], hand=[0.0, 0.0, 1.2]))
        except error as exc:
            print('Expected rejection', dist, exc)
        else:
            raise AssertionError(f'invalid carry accepted: {dist}')
    print('PASS CPU stub, offsets (mm):', dict(counts), 'max steps:', longest)


if __name__ == '__main__':
    check()
