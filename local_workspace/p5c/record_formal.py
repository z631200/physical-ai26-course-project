"""C3 formal ten. Frozen from E69 record_trial.py with formal-only paths and provenance. Skip unselected resets without taking actions."""
import json
import os
from pathlib import Path
import runpy
import sys

WS = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WS / 'p5c'), str(WS)]
PICKS = tuple(range(1,47,5))


def main():
    dest = WS/'p5c/formal_r1'
    if sys.argv[1:] != ['--record-formal'] or not dest.is_dir() or dest.resolve()!=dest:
        raise SystemExit('Use bash p5c/c3.sh record')
    picks = PICKS
    repo = 'local/cup_p5c_ten'
    root = dest/'datasets'/repo
    if root.exists() or (dest/'diag.jsonl').exists():
        raise FileExistsError(dest)
    os.environ['HF_LEROBOT_HOME'] = str(dest/'datasets')
    with (WS/'diagnostics/cup_v5_eval.jsonl').open() as f:
        if json.loads(next(f))['seed'] != 505:
            raise ValueError('expected V5 seed 505')
        starts = {r['attempt']: r['start'] for r in map(json.loads, f)}
    task = 'HCIS-CupStacking-SingleArm-v0'
    sys.argv = ['scripts/datagen/generate.py', '--task', task, '--num_envs', '1',
                '--num_demos', str(len(picks)), '--seed', '505', '--device', 'cuda:0',
                '--enable_cameras', '--headless', '--record', '--use_lerobot_recorder',
                '--lerobot_dataset_repo_id', repo]
    g = runpy.run_path(sys.argv[0], run_name='cup_course_helpers')
    app = g['simulation_app']
    env = rec = diag = None
    try:
        import gymnasium as gym
        import torch
        from cup_sm_p5c import CupStackingStateMachineP5C
        from cup_diag import CupDiag
        from simulator.utils.scene_factors import light_values

        cfg = g['parse_env_cfg'](task, device='cuda:0', num_envs=1)
        cfg.use_teleop_device('keyboard')
        cfg.seed = 505
        opts = g['args_cli']
        g['_configure_env_cfg'](cfg, opts, False, './datasets', 'dataset.hdf5')
        cfg.events.domain_randomize_0.params['pose_ranges'] = {
            c: {'x':(-.1,.1), 'y':(-.1,.1), 'z':(0.,0.)} for c in ('blue_cup','pink_cup')}
        cfg.scene.blue_cup.init_state.pos = (8.90,6.48,1.)
        cfg.scene.pink_cup.init_state.pos = (9.10,6.48,1.)
        light = cfg.events.domain_randomize_1.params
        light.update(intensity_range=(2500.,8000.), color_temperature_range=(3000.,6500.))
        env = gym.make(task, cfg=cfg).unwrapped
        g['_replace_recorder_manager'](env,cfg,opts)
        rec = env.recorder_manager
        dataset = rec._dataset_file_handler._lerobot_dataset
        if Path(dataset.root).resolve() != root:
            raise RuntimeError(dataset.root)
        diag = CupDiag(env, dest/'diag.jsonl', header=dict(mode='formal', seed=505, picks=picks,
                       dataset=str(root), sm='p5c', sensors=list(env.scene.sensors)))
        sm = CupStackingStateMachineP5C(picks[0])
        sm.setup(env)
        env.reset()
        with torch.inference_mode():
            for i in range(1, picks[-1]+1):
                if i not in picks:
                    # Seed 505 V5 uses one extra CUDA draw per stepped episode.
                    # Preserve the RNG position without recording actions for skipped starts.
                    for key in ('blue','pink'):
                        xyz = env.scene[key+'_cup'].data.root_pos_w[0]-env.scene.env_origins[0]
                        if [round(x,4) for x in xyz.tolist()] != starts[i][key]:
                            raise RuntimeError(f'wrong skipped reset {i}: {xyz}')
                    torch.rand((1,6), device=env.device)
                    env.reset()
                    continue
                sm.reset_for_start(i)
                diag.start(i)
                actual = diag.a['start']
                print('C1 START', i, sm.shift_mm, actual, flush=True)
                if any(actual[k] != starts[i][k] for k in ('blue','pink')):
                    raise RuntimeError(f'wrong start {i}, expected {starts[i]}')
                lamp = [round(float(v),3) for v in light_values(env.scene,'rect_light',[0])[0]]
                trace = []
                for step in range(1,1201):
                    if not app.is_running():
                        raise RuntimeError('interrupted')
                    sm.pre_step(env)
                    action = sm.get_action(env)
                    env.step(action)
                    diag.update(step,action,sm._event)
                    if sm._event in (4,5,6):
                        trace.append([step,sm._event,diag.last])
                    sm.advance()
                    fell = g['_any_object_fell'](env,('blue_cup','pink_cup'),0.)
                    if sm.is_episode_done or fell:
                        break
                yaw = sm._gripper_down_yaw_offset_w
                r = diag.finish(step, sm.check_success(env), fell, 'done' if sm.is_episode_done else 'aborted',
                                None if yaw is None else float(yaw[0]))
                ok = bool(sm.is_episode_done and not fell and not sm.capped and r['sm_success']
                          and r['eval_success'] and not r['flags'] and r['lost_step'] is None)
                r.update(saved_this=ok, sm='p5c', sm_log=sm.log, phase_steps=sm.phase_steps,
                         reach_steps=sm.reach_steps, capped=sm.capped, shift_mm=sm.shift_mm,
                         arrivals=sm.arrivals, light=lamp, task=env.cfg.task_text(env,0), post=trace)
                g['auto_terminate'](env,ok)
                env.reset()
                g['auto_terminate'](env,False)
                saved = int(rec.exported_successful_episode_count)
                diag.write(r,saved)
                print('C1 RESULT',i, step, sm.arrivals, saved, r['flags'], flush=True)
                if not ok or saved != picks.index(i)+1:
                    raise RuntimeError(f'failed formal start {i}')
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        try:
            if rec is not None:
                rec.finalize()
                if sys.exc_info()[0] is None:
                    if not (root/'meta/info.json').exists():
                        raise RuntimeError('dataset not finalized')
                    print('C1 FINALIZED',root,flush=True)
        finally:
            if diag is not None:
                diag.close()
            if env is not None:
                env.close()
            app.close()


if __name__ == '__main__':
    main()
