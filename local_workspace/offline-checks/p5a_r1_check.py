"""Offline checks of P5-A revision 1 using the recorded A2 guard requests."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5a_check as check
import v7_check as stub
stub._install_stub()
import torch
from cup_sm_p5a import CupStackingStateMachineP5A as Hybrid
from cup_v7_profile import SCurveMove


def replay(r, revised):
    """Reproduce the recorded hold schedule. This tests timing, not the closed-loop response."""
    meta = r['moves']['carry']
    length = meta['length_mm'] / 1000
    move = SCurveMove([-length, 0., 0.], [0., 0., 0.], n_dec=150)
    assert move.planned_steps == meta['planned_steps']
    sm = Hybrid(tail_guard=revised)
    sm._along = SimpleNamespace(a=0.,max_a=0.,a_max=.001)
    if revised:
        move.release_guard = sm._release_guard
    start = sum(r['phase_steps'][:4])
    for i, row in enumerate(r['along_log']):
        # Replay x and v logged at proposed holds. Non-holds simply advance one sample.
        # Reconstruct the transverse and 3D distances from rounded post-step positions.
        if 'held' in row[6]:
            x, v = row[7]/1000, row[8]/1000
            hand, old = r['sm_post_log'][start+i-1], r['sm_post_log'][start+i-2]
            goal = [r['sm_log'][start][11+j]+r['carry_offset_xy'][j] for j in range(2)]
            y = math.sqrt(max(0, math.dist(hand[5:7],goal)**2-x*x))
            dz = math.sqrt(max(0, math.dist(hand[5:8],old[5:8])**2-v*v))
            move.step([x,y,0], [x-v,y,dz])
        else:
            move.step()
        if not revised:
            assert move.last_held == ('held' in row[6])
        sm._along.a = row[5] / 1000
        sm._along.max_a = max(sm._along.max_a,sm._along.a)
        if move.done:
            break
    return move.k, move.steps_taken, move.holds, sm.tail_releases


def main():
    parse = check.runpy.run_path(str(check.WS/'record-cups.py'))['parse_args']
    assert parse(['auto','--sm','p5a','--p5a-tail-guard'])[1].p5a_tail_guard
    sm = Hybrid(tail_guard=True)
    assert sm.config_summary() == check.reference(True)
    sm._along = SimpleNamespace(a=.001,max_a=.001,a_max=.001)
    mv = SCurveMove([-.209,0,0], [0.,0,0], n_dec=150)
    mv.release_guard = sm._release_guard
    hand = [.0008,0.,0.]
    prev = [.00079,0.,0.]
    mv.step(hand,prev)
    assert mv.last_held
    while mv.planned_steps-mv.k > 15:
        mv.step()
    assert math.dist(mv.ref(),mv.goal) > .00005
    mv.step(hand,prev)
    assert mv.last_held
    mv.step()
    k = mv.k
    for h, p in [(hand,[.00077,0.,0.]), (hand,[.00079,0.,.00031]),
                 ([.0008,.003,0.],[.00079,.003,0.]), ([-.00001,0.,0.],[-.00002,0.,0.])]:
        mv.step(h,p)
        assert mv.last_held and mv.k == k
    sm._along.max_a = sm._along.a = .0008
    mv.step(hand,prev)
    assert mv.last_held
    sm._along.max_a = .001
    sm._along.a = 0.
    mv.step(hand,prev)
    assert mv.last_held and not sm.tail_releases
    sm._along.a = .001
    mv.step(hand,prev)
    assert not mv.last_held and mv.k == k+1 and mv.last_guard[-1]=='slow_tail'
    sm.reset()
    assert not sm.tail_releases and sm._move is None
    print('PASS bounds, one-sample progress, reset and CLI')
    _, rows = check.read_batch('p5a_trial',10,'p5a')
    changes = []
    for r in rows:
        a = replay(r,False)
        b = replay(r,True)
        reach = r['reach_steps'][4]
        assert a[1] == (reach+1 if reach is not None else 400)
        if b[3]:
            changes.append(r['attempt'])
            print('first eligible',b[3][0])
        else:
            assert a == b
        print('attempt',r['attempt'],'old (progress, steps, holds)',a[:3],'revised',b[:3])
    assert changes == [4] and replay(rows[3],False)[:3] == (201,400,199)
    assert replay(rows[3],True)[0] == 207 and replay(rows[3],True)[1] <= 398
    # Closed-loop CPU stand-in. Preserve the entire original trace when the rule never fires.
    for dtype in (torch.float32, torch.float64):
        actions = []
        for mode in (False,True):
            env = stub.StubEnv([8.9,6.48,.965],[9.15,6.55,.965],[9.,6.3069,1.49],dtype=dtype)
            controller = Hybrid(tail_guard=mode)
            controller.reset()
            while not controller.is_episode_done:
                a = controller.get_action(env)
                env.step(a)
                controller.after_step(env)
                controller.advance()
            assert not controller.tail_releases and not controller.capped
            actions.append((controller.commands,controller.settle_log,controller.post_log))
        assert actions[0] == actions[1]
    print('PASS A2 hold replay and unchanged controls on two stub episodes. No inferred C2 or simulator result.')


if __name__ == '__main__':
    main()
