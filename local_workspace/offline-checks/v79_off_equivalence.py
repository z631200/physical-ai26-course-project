"""V7.9 check (handoff 2.4.32): the pre-V7.9 profile + state machine (offline-checks/pre-v79/, copies taken
before the V7.9 edits) against the current code with carry_first_brake unset, on the same stub runs: V7.0 ... V7.7-C2,
V7.8 and V7.8-C2 settings (also along_log and the along summary), with and without a held sag, two carry directions, float64 and float32
stub tensors. Actions, logs, reasons, segments, lat/cmd/prog/late logs must match exactly; moves may only
gain new keys.

usage (repo dir): .venv/bin/python -I ../offline-checks/v79_off_equivalence.py [dir with the old copies]
"""
import importlib
import os
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(WS, 'offline-checks', 'pre-v79')
sys.path.insert(0, WS + '/offline-checks')
import v7_check as chk  # noqa: E402
chk._install_stub()
import torch  # noqa: E402

CONFIGS = [('V7.0', dict()), ('V7.1', dict(carry_dec=150)), ('V7.2', dict(carry_dec=150, lat_fb=True)),
           ('V7.3-A', dict(carry_dec=150, lat_fb=True, cmd_check='fix')),
           ('V7.3-B', dict(carry_dec=150, lat_fb=True, cmd_check='fix', prog_limit=True)),
           ('V7.4', dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True)),
           ('V7.5-A', dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, hold_retreat=True)),
           ('V7.5-B', dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10)),
           ('V7.6', dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True)),
           ('V7.7-A', dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                           along_damp=True)),
           ('V7.7-B', dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                           along_damp=True, along_aw=True)),
           ('V7.7-C1', dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                            along_damp=True, along_aw=True, settle_mode='c1')),
           ('V7.7-C2', dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                            along_damp=True, along_aw=True, settle_mode='c2')),
           ('V7.8', dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                         along_damp=True, along_aw=True, along_tail=True)),
           ('V7.8-C2', dict(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=0.10, hold_retreat=True,
                            along_damp=True, along_aw=True, along_tail=True, settle_mode='c2'))]


def run(path, kw, held_bias, blue, pink, dtype):
    for m in ('cup_v7_profile', 'cup_sm_v7'):
        sys.modules.pop(m, None)
    sys.path.insert(0, path)
    v7 = importlib.import_module('cup_sm_v7')
    sys.path.remove(path)
    env = chk.StubEnv(blue, pink, [8.99, 6.31, 1.49], held_bias=held_bias, dtype=dtype)
    sm = v7.CupStackingStateMachineV7()
    sm.configure(**kw)
    sm.reset()
    acts, n = [], 0
    while not sm.is_episode_done and n < 4000:
        a = sm.get_action(env)
        acts.append(a[0].tolist())
        env.step(a)
        sm.after_step(env)
        sm.advance()
        n += 1
    reasons = sm.finish_checks()
    logs = [getattr(sm, k, None) for k in ('lat_log', 'prog_log', 'late_log', 'along_log', 'settle_log')]
    cmd = None if getattr(sm, '_strict', None) is None else sm._strict.rows
    return dict(acts=acts, log=sm.log, post=sm.post_log, reasons=reasons, seg=sm.segments, logs=logs, cmd=cmd,
                moves=sm.moves, variant=sm.variant, file=v7.__file__, along=getattr(sm, 'along', None))


def old_keys_same(new, old):
    if isinstance(old, dict):
        return isinstance(new, dict) and all(k in new and old_keys_same(new[k], v) for k, v in old.items())
    return new == old


ok = True
for name, kw in CONFIGS:
    for dt in (torch.float64, torch.float32):
        for hb in ((0, 0, 0), (0.0004, -0.003, -0.0015)):
            for blue, pink in (([8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ([9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
                o = run(OLD, kw, hb, blue, pink, dt)
                n = run(WS, kw, hb, blue, pink, dt)
                same = all(o[k] == n[k] for k in ('acts', 'log', 'post', 'reasons', 'seg', 'logs', 'cmd', 'variant'))
                mv = old_keys_same(n['moves'], o['moves']) and old_keys_same(n['along'], o['along'])
                ok &= same and mv
                if name.startswith('V7.8'):          # explicit H = 4 must also reproduce the old code
                    n4 = run(WS, dict(kw, carry_first_brake=4), hb, blue, pink, dt)
                    same4 = all(o[k] == n4[k] for k in ('acts', 'log', 'post', 'reasons', 'seg', 'logs', 'cmd', 'variant'))
                    ok &= same4
                    print(f'{name:<6} {str(dt)[-7:]} sag {hb} {blue[:2]}->{pink[:2]}: explicit H=4 identical {same4}')
                print(f'{name:<6} {str(dt)[-7:]} sag {hb} {blue[:2]}->{pink[:2]}: {len(n["acts"])} steps, identical {same}, '
                      f'moves (old keys) {mv}  [{o["file"].split("/")[-2]} vs {n["file"].split("/")[-2]}]')
print('RESULT', 'PASS' if ok else 'FAIL')
