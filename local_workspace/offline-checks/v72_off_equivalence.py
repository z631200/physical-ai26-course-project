"""V7.2 check (handoff 2.4.3): the pre-V7.2 profile + state machine (offline-checks/pre-v72/, copies taken
before the V7.2 edits) against the current code with the feedback off, on the same stub runs (V7.0 and V7.1
decel, with and without a held sag, two carry directions). Actions, logs, reasons and segments must match exactly.

usage (repo dir): .venv/bin/python -I ../offline-checks/v72_off_equivalence.py [dir with the old copies]
"""
import importlib
import os
import sys
WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(WS, 'offline-checks', 'pre-v72')
sys.path.insert(0, WS + '/offline-checks')
import v7_check as chk
chk._install_stub()

def run(path, carry_dec, held_bias, blue, pink):
    for m in ('cup_v7_profile', 'cup_sm_v7'):
        sys.modules.pop(m, None)
    sys.path.insert(0, path)
    v7 = importlib.import_module('cup_sm_v7')
    sys.path.remove(path)
    env = chk.StubEnv(blue, pink, [8.99, 6.31, 1.49], held_bias=held_bias)
    sm = v7.CupStackingStateMachineV7(); sm.configure(carry_dec=carry_dec); sm.reset()
    acts, n = [], 0
    while not sm.is_episode_done and n < 4000:
        a = sm.get_action(env); acts.append(a[0].tolist()); env.step(a); sm.after_step(env); sm.advance(); n += 1
    reasons = sm.finish_checks()
    return acts, sm.log, sm.post_log, reasons, sm.moves, sm.segments, v7.__file__

ok = True
for carry_dec in (45, 150):
    for hb in ((0, 0, 0), (0, -0.003, -0.0015)):
        for blue, pink in (([8.90, 6.45, 1.0], [9.10, 6.45, 1.0]), ([9.05, 6.40, 1.0], [8.93, 6.50, 1.0])):
            o = run(OLD, carry_dec, hb, blue, pink)
            n = run(WS, carry_dec, hb, blue, pink)
            same = o[0] == n[0] and o[1] == n[1] and o[2] == n[2] and o[3] == n[3] and o[5] == n[5]
            mv = all(all(n[4][k].get(kk) == vv if not isinstance(vv, dict) else all(n[4][k][kk].get(a) == b for a, b in vv.items()) for kk, vv in v.items()) for k, v in o[4].items())   # old keys (V7.3 adds raw fields)
            ok &= same and mv
            print(f'carry dec {carry_dec}, sag {hb}, {blue[:2]}->{pink[:2]}: {len(n[0])} steps, actions/logs/reasons/segments identical {same}, moves identical (old keys) {mv}  [{o[6].split("/")[-2]} vs {n[6].split("/")[-2]}]')
print('RESULT', 'PASS' if ok else 'FAIL')
