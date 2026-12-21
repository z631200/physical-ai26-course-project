"""C7 passive capture after exactly 200/300 transitions, before the next action."""
import runpy, sys
from pathlib import Path
import gymnasium as gym
import numpy as np

dest = Path(sys.argv[sys.argv.index('--diag-out')+1]).parent
make_env = gym.make

def capture(*args, **kwargs):
    wrapped = make_env(*args, **kwargs)
    env = wrapped.unwrapped
    reset, step = env.reset, env.step
    ep, t = -1, 0
    actions = []

    def start(*a, **k):
        nonlocal ep,t
        result = reset(*a, **k)
        ep += 1
        t = 0
        actions.clear()
        return result

    def advance(action):
        nonlocal t
        if 200 <= t < 400:
            actions.append(action[0].detach().cpu().numpy().copy())
        result = step(action)
        t += 1
        if t in (200,300):
            obs = result[0]['policy']
            np.savez(dest/f'{ep:02}_{t}.npz', **{
                k:obs[k][0].detach().cpu().numpy() for k in ('front','wrist','joint_pos')})
        if t==400:
            np.save(dest/f'{ep:02}_actions.npy',np.stack(actions))
            print('C7 captured',ep,flush=True)
        return result

    env.reset,env.step=start,advance
    return wrapped

gym.make=capture
runpy.run_path(str(Path(__file__).with_name('rollout-diag.py')), run_name='__main__')
