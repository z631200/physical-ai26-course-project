"""P5-A offline tests and fail-closed gates. No simulator imports or launches."""
import argparse
import contextlib
import io
import json
import math
from pathlib import Path
import runpy
import sys

WS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WS), str(WS / 'offline-checks')]
DS = WS / 'physical-ai26-course-project/datasets/local'
OUT = WS / 'experiment_records/p5'
V5 = 'cup_v5_eval'
V78 = 'cup_v78_c2_act_b505'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def reference(revised=False):
    with (WS / 'diagnostics' / (V78 + '.jsonl')).open() as f:
        cfg = json.loads(next(f))['v7']
    require(cfg['variant'] == 'V7.8-C2', 'unexpected V78 header')
    del cfg['above_blue']
    result = dict(base='v5', carry_event=4, controller=cfg, save_rule='eval', handoff='last IK target')
    if revised:
        result['tail_guard'] = dict(version=1, remaining_mm=.05, vh_mm=.02, xy_mm=3., step_mm=.3,
                                    require_pullback=True, require_saturation=True)
    return result


def test_cli():
    parse = runpy.run_path(str(WS / 'record-cups.py'))['parse_args']
    for name in ['official', 'v2', 'v3', 'v4', 'v5', 'v6', 'v7', 'p5a']:
        require(parse(['auto', '--sm', name])[1].sm == name, name)
    require(parse(['manual'])[2] and parse(['auto'])[1].sm == 'official', 'defaults')
    v78 = (WS / 'run-p2-collect.sh').read_text().split('V78=(', 1)[1].split(')', 1)[0].split()
    args = parse(['auto', *v78, '--export-mode', 'act'])[1]
    require(args.sm == 'v7' and args.v7_settle == 'c2' and args.export_mode == 'act', 'P2 CLI')
    for n in [10, 50]:
        opts = f'auto --sm p5a --save-rule eval --cup-range eval --light-range eval --seed 505 --count {n} --views'
        require(parse(opts.split())[3] == n, 'P5 CLI')
    for bad in ['manual --sm p5a', 'auto --sm p5a --save-rule sm', 'auto --sm p5a --export-mode act',
                'auto --sm p5a --v7-along-tail', 'auto --sm p5a --v7-carry-dec 150']:
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                parse(bad.split())
            except SystemExit as e:
                if e.code == 2:
                    continue
        raise ValueError('CLI accepted ' + bad)
    print('PASS CLI defaults, official/v2-v7, P2 V78, P5-A 10/50, 5 invalid combinations')


def check_motion(r):
    """Check a complete episode. P2/strict overshoot warnings do not decide acceptance."""
    sizes = r['phase_steps']
    require(len(sizes) == 8 and sum(sizes) == r['steps'] <= 1200, 'timeline or 1200-step limit')
    require(not r['capped'] and all(0 < n <= 400 for n in sizes), 'capped phase')
    require(r['end_reasons'] == ['v5 hold'] * 4 + ['settled'] + ['v5 hold'] * 3, 'phase endings')
    for i, hold in enumerate([20, 20, 30, 20, None, 10, 26, 0]):
        if hold is not None:
            require(sizes[i] == r['reach_steps'][i] + 1 + hold, f'V5 dwell phase {i+1}')
    log, post, cmd = r['sm_log'], r['sm_post_log'], r['ik_log']
    clock = [[k, e] for k, e in enumerate(e for e, n in enumerate(sizes) for _ in range(n))]
    for rows, width in [(log, 15), (post, 18), (cmd, 6)]:
        require([x[:2] for x in rows] == clock, 'step or phase mismatch')
        require(all(len(x) == width and all(math.isfinite(v) for v in x[:min(width,15)]) for x in rows),
                'incomplete or nonfinite motion log')
    require(all(x[5] == (-1 if 2 <= x[1] <= 5 else 1) for x in cmd), 'gripper changed early')
    a, b = sum(sizes[:4]), sum(sizes[:5])
    offset = r['carry_offset_xy']
    require(len(offset) == 2 and all(abs(log[a][5+j]-log[a][8+j]-offset[j]) < 1.1e-5 for j in range(2)),
            'carry offset')
    require(cmd[b-1][2:4] == cmd[b][2:4] and all(x[2:4] == cmd[b][2:4] for x in cmd[b:]), 'xy handoff')
    jumps = [1000 * math.dist(cmd[i-1][2:5], cmd[i][2:5]) for i in [a, b]]
    require(jumps[0] <= 1.802 and jumps[1] <= 1.002, 'boundary jump')
    settle = r['settle_log']
    summary = r['moves']['carry']['settle']
    require(len(settle) >= 3 and [x[-1] for x in settle[-3:]] == [1, 2, 3]
            and settle[-1][:2] == [b-1, sizes[4]] and summary['mode'] == 'c2'
            and summary['first_c2'] == summary['settle_step'] == sizes[4], 'C2 changeover')
    return jumps


def test_controller():
    import v7_check as chk
    chk._install_stub()
    import torch
    import cup_sm_v5 as v5
    import cup_sm_v7 as v7
    from cup_sm_p5a import CupStackingStateMachineP5A as Hybrid
    sm = Hybrid()
    require(sm.config_summary() == reference(), 'config differs from P2 header')
    print('PASS P2 V7.8-C2 header, H=4 dec=150 Ki=0.10 tail=0.03')

    def env_for(dtype, pink, bias):
        return chk.StubEnv([8.9, 6.48, .965], pink, [9., 6.3069, 1.49], held_bias=bias, dtype=dtype)

    def episode(machine, env, compare=False):
        machine.reset()
        require(machine._total == machine._event == machine._step_count == 0 and not machine.log, 'reset')
        if isinstance(machine, Hybrid):
            require(not machine.commands and not machine.post_log and not machine.moves
                    and not machine.settle_log and machine._last_target is None and machine._prev_ee is None
                    and machine._lat is None and machine._offset_xy is None, 'leaked carry state')
        actions = []
        oracle = v5.CupStackingStateMachineV5()
        oracle.reset()
        while not machine.is_episode_done:
            e, step = machine._event, machine._step_count
            if compare and not step and e in (4, 5):
                if e == 4:
                    oracle = v7.CupStackingStateMachineV7()
                    oracle.configure(carry_dec=150, lat_fb=True, cmd_check='fix', along_fb=True, along_ki=.10,
                                     hold_retreat=True, along_damp=True, along_aw=True, along_tail=True, settle_mode='c2')
                    oracle.reset()
                    oracle._prev_ee = torch.tensor([previous_hand], dtype=env.dtype)
                else:
                    require(oracle.settle_log == machine.settle_log and oracle.along_log == machine.along_log
                            and oracle.lat_log == machine.lat_log, 'feedback or C2 differs')
                    oracle = v5.CupStackingStateMachineV5()
                    oracle.reset()
                oracle._event, oracle._total = e, len(actions)
                oracle._ref = torch.tensor([actions[-1][:3]], dtype=env.dtype)
            previous_hand = env.robot.ee[0].tolist()
            # Course pre_step is a no-op. Both controllers see the same pre-command state.
            if hasattr(machine, 'pre_step'):
                machine.pre_step(env)
            action = machine.get_action(env)
            if compare:
                require((oracle._event, oracle._step_count) == (e, step) and torch.equal(action, oracle.get_action(env)),
                        f'oracle mismatch event={e} step={step}')
                oracle.advance()
                require(oracle._event == e + int(step + 1 >= machine._events_dt[e]), 'oracle changeover')
            actions.append(action[0].tolist())
            env.step(action)
            if hasattr(machine, 'after_step'):
                machine.after_step(env)
            machine.advance()
            require(len(actions) <= 3200, 'clock stuck')
        return actions

    for dtype, pink, bias in [(torch.float32, [9.15, 6.55, .965], [.00035, -.00065, 0]),
                              (torch.float64, [9.05, 6.40, .965], [-.0002, .0006, 0])]:
        old, off = v5.CupStackingStateMachineV5(), Hybrid(hybrid=False)
        require(episode(old, env_for(dtype, pink, bias)) == episode(off, env_for(dtype, pink, bias))
                and old.log == [x[:14] for x in off.log] and old.phase_steps == off.phase_steps
                and old.reach_steps == off.reach_steps and old.capped == off.capped, 'V5 off equivalence')
        actions = episode(sm, env_for(dtype, pink, bias), True)
        data = sm.diagnostics()
        require(not any('never ran' in s for s in data['carry_warnings']), 'spurious warning')
        record = dict(data, steps=len(actions), phase_steps=sm.phase_steps, reach_steps=sm.reach_steps,
                      capped=sm.capped, end_reasons=sm.end_reasons, sm_log=sm.log, sm_post_log=sm.post_log,
                      settle_log=sm.settle_log, moves=sm.moves)
        jumps = check_motion(json.loads(json.dumps(record, allow_nan=False)))
        require(data['place_start_xy_mm'] is not None, 'missing P2 diagnostic')
        check_motion(dict(record, place_over_3mm=True, carry_warnings=['overshoot']))
        broken = [x.copy() for x in sm.commands]
        broken[sum(sm.phase_steps[:5])][2] += .001
        for bad in [dict(ik_log=broken), dict(steps=1201), dict(capped=[4]), dict(settle_log=sm.settle_log[:-1])]:
            try:
                check_motion(dict(record, **bad))
            except ValueError:
                continue
            raise ValueError(f'accepted invalid {list(bad)}')
        print(f'PASS {dtype} V5 off={len(old.log)} steps, hybrid={len(actions)} exact actions and timing, '
              f'phases={sm.phase_steps}, boundary mm={[round(j, 6) for j in jumps]}')

    for distance in (0., .0005, .25):
        sm.reset()
        env = env_for(torch.float64, [8.9 + distance, 6.48, .965], [0]*3)
        sm._event, sm._ref = 4, env.robot.ee.clone()
        # Keep the hand still. For the long carry the reference arrives but the hand never does.
        while sm._event == 4 and sm._total <= 400:
            sm.get_action(env)
            sm.after_step(env)
            sm.advance()
        require(sm._event == 5 and (sm._total == 400 and sm.capped == [4] if distance == .25 else
                                    sm._total < 400 and sm.end_reasons == ['settled']), f'distance {distance}')
        if distance == 0:
            require(sm._s_nodir >= 3, 'zero-distance fallback')
    sm.reset()
    sm._event, sm._reached = 4, 0
    sm._move = chk._Mv([0., 0., 0.], [.5, 0., 0.])
    sm._goal_w = torch.tensor([sm._move.goal], dtype=torch.float64)
    sm.moves['carry'] = {}
    ok = (0., 0., False)
    seq = [ok, ok, ok, (0., None, False), ok, (0., 0., True), ok, (.00003, 0., False),
           (0., .000012, False), ok, ok, ok]
    result = chk._feed(sm, torch, seq)
    require([x[0]['c2'] for x in result] == [0,1,2,0,1,0,1,0,0,1,2,3] and result[-1][1] == 'settled'
            and all(x[1] is None for x in result[:-1]), 'C2 counter')
    print('PASS consecutive resets, zero/0.5 mm, 400-step cap, missing readings, held guard, vh/da, 3-step C2')


def read_batch(name, count, sm):
    from p2_collect_compare import jl
    header, rows = jl(WS / 'diagnostics' / (name+'.jsonl'))
    expected = dict(type='header', mode='auto', sm=sm, count=count, seed=505, cup_range='eval',
                    light_range='eval', save_rule='eval')
    require(all(header.get(k) == v for k,v in expected.items()), f'{name} header')
    require([r['attempt'] for r in rows] == list(range(1,count+1)), f'{name} incomplete/duplicate attempts')
    return header, rows


def baseline():
    from p5a_dataset import inspect_data
    _, base = read_batch(V5, 50, 'v5')
    require(all(r['saved_this'] and r['saved_total'] == r['attempt'] for r in base), 'V5 saved order')
    return base, inspect_data(DS/V5,base)


def metrics(r):
    from p2_collect_compare import overshoot
    log = r['sm_log']
    peak, crosses = overshoot(log,4)
    xy = lambda row: round(math.dist(row[8:10],row[11:13])*1000,4) if row else None
    place = next((row for row in log if row[1] == 5), None)
    release = next((row for row in log if row[1] == 6), None)
    return dict(reset={k:r['start'][k] for k in ('blue','pink')}, lifted=r['lift_step'] is not None,
                lift_step=r['lift_step'], carry_peak_mm=peak, crossings=crosses, before_place_mm=xy(place),
                after_place_mm=xy(release), gripper=[(e['event'],e['step'],e['width']) for e in r['events']
                                                    if e['event'] in ('close','open')],
                min_closed_width=r['min_closed_width'], steps=r['steps'], seconds=r['steps']/60,
                wall_seconds=r.get('wall_seconds'), phase_steps=r['phase_steps'], capped=r['capped'],
                saved=r['saved_this'], label=r['label'], save_reason=r.get('save_reason'),
                warnings=r.get('carry_warnings'), over_3mm=r.get('place_over_3mm'))


def match_pair(r, v, frame, vframe):
    for k in ('blue','pink'):
        require(r['start'][k] == v['start'][k], f'reset {k}')
        require(frame[k] == vframe[k], f'first saved {k}')
    require(frame['light'] == vframe['light'] and r['light'] == [round(x,3) for x in vframe['light']], 'lighting')
    require(r['task'] == frame['task'] == vframe['task'], 'task')


def validation(stage, result):
    from p5a_dataset import inspect_data
    trial = stage.startswith('trial')
    revised = stage.endswith('_r1')
    name, count = ('p5a_trial',10) if trial else ('cup_p5a_hybrid',50)
    if revised:
        name += '_r1'
    marker = 'trial_r1_root.txt' if revised else 'trial_root.txt'
    parent = Path((OUT/marker).read_text().strip())/'lerobot/local' if trial else DS
    root = (parent/name).resolve()
    h, rows = read_batch(name,count,'p5a')
    cfg = reference(revised)
    require(h['p5a'] == cfg and h['export_mode'] is None and Path(h['dataset']).resolve() == root, 'config or root')
    base, original = baseline()
    saved = [r for r in rows if r['saved_this']]
    result.update(attempts=len(rows), saved=len(saved), paired=0, pairs=[], dataset=str(root), config=cfg)
    errors = result['errors']
    for r,v in zip(rows,base):
        i = r['attempt']
        pair = dict(attempt=i, v5=metrics(v), baseline_first=original['episodes'][i-1])
        result['pairs'].append(pair)
        try:
            json.dumps(r,allow_nan=False)
            pair.update(hybrid=metrics(r), task=r['task'], light=r['light'])
            require(r['light'] == [round(x,3) for x in pair['baseline_first']['light']] and
                    r['task'] == pair['baseline_first']['task'] and pair['hybrid']['reset'] == pair['v5']['reset'],
                    'reset/light/task mismatch')
            require(r['sm']=='p5a' and r['p5a']==cfg and r['save_rule']=='eval', 'controller')
            require(r['saved_total'] == sum(x['saved_this'] for x in rows[:i]), 'saved_total')
            require(r['saved_this'] == r['eval_rule_ok'] == (r['sm_success'] and r['eval_success']), 'eval decision')
            require(r['saved_this'] and r['save_reason']=='saved', f"{r['label']} / {r['save_reason']}")
            require(r['lift_step'] is not None and [e[0] for e in pair['hybrid']['gripper']] == ['close','open'],
                    'lift or gripper events')
            pair['boundary_mm'] = check_motion(r)
            pair['settle'] = r['moves']['carry']['settle']
            if revised:
                pair['tail_releases'] = r['tail_releases']
                # Same diagnostic-only V7 checks as A2. A rejected feedback update
                # (infeasible) does not imply that the resulting IK target exceeded a limit.
                pair['carry_diagnostics'] = dict(cmd_violated=r['cmd_check']['cmd_violated'],
                                                 n_step_over=r['along']['n_step_over'],
                                                 infeasible=r['along']['infeasible'])
                for x in r['tail_releases']:
                    require(0 <= x['left_mm'] <= .05 and x['pullback_mm'] >= x['left_mm']
                            and x['peak_pullback_mm'] >= 1 and x['pullback_mm'] >= .95
                            and x['hand_past_mm'] >= 0 and 0 < x['speed_mm'] <= .02
                            and x['xy_mm'] < 3 and x['step_mm'] < .3
                            and 1 < x['carry_step'] <= r['reach_steps'][4]+1
                            and 'held' not in r['along_log'][x['carry_step']-1][6], 'tail release bounds')
        except (ValueError, KeyError, TypeError, IndexError) as e:
            errors.append(f'attempt {i}: {e}')
    if not saved:
        errors.append('no saved episodes')
        return
    dataset = inspect_data(root,saved,videos=not trial)
    result.update(frames=dataset['frames'], stats_errors=dataset['stats_errors'], video_samples=dataset['video_samples'])
    for r,frame in zip(saved,dataset['episodes']):
        i = r['attempt']-1
        pair = result['pairs'][i]
        pair['first_saved'] = frame
        try:
            match_pair(r,base[i],frame,pair['baseline_first'])
            result['paired'] += 1
        except (ValueError, KeyError, TypeError, IndexError) as e:
            errors.append(f'attempt {i+1}: {e}')
    if result['paired'] != count:
        errors.append(f"only {result['paired']}/{count} paired; stop before training")
        if not trial:
            result['recovery'] = '保留原始嘗試。兩組用同一批新起點補採，共同驗收 50 對後以相同設定重訓兩組。'


def selftest():
    test_cli()
    test_controller()
    from p2_collect_compare import jl
    from p5a_dataset import inspect_data
    v, data = baseline()
    _, old = jl(WS/'diagnostics'/(V78+'.jsonl'))
    kept = [r for r in old if r['saved_this']]
    existing = inspect_data(DS/V78,kept)
    for r,f in zip(kept,existing['episodes']):
        i = r['attempt']-1
        # This archive predates task logging. Read task from its saved dataset.
        match_pair(dict(r,task=f['task']),v[i],f,data['episodes'][i])
    require(len(kept)==36, 'unexpected P2 archive')
    print(f"PASS archive reader V5={len(v)}/{data['frames']} frames, V78 saved={len(kept)}/{len(old)}, "
          "36 matched by attempt, reset/first frame/light/task")
    f = data['episodes'][0]
    r = dict(v[0],task=f['task'],light=[round(x,3) for x in f['light']])
    for bad in [dict(f,task='wrong'),dict(f,light=[0,0]),dict(f,blue=[0,0,0])]:
        try:
            match_pair(r,v[0],bad,f)
        except ValueError:
            continue
        raise ValueError('accepted mismatched pair')
    print('PASS rejected corrupted task, light and first position')
    print('A1 PASS (offline only; no P5 recordings)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['selftest','trial','formal','trial_r1','formal_r1'])
    stage = parser.parse_args().stage
    if stage == 'selftest':
        selftest()
        return
    target = OUT/(stage+'.json')
    if target.exists():
        raise SystemExit(f'Preserving existing report: {target}')
    result = dict(stage=stage,errors=[])
    try:
        validation(stage,result)
    except Exception as exc:
        result['errors'].append(f'{type(exc).__name__}: {exc}')
    result['status'] = 'BLOCKED' if result['errors'] else 'PASS'
    if 'attempts' in result:
        with target.open('x') as f:
            json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.write('\n')
        print(target)
    for error in result['errors']:
        print(error,file=sys.stderr)
    print(stage,result['status'],{k:result[k] for k in ('attempts','saved','paired','frames') if k in result})
    return int(bool(result['errors']))


if __name__ == '__main__':
    sys.exit(main())
