"""Run from the course simulator shell. One environment, no data collection."""
from isaaclab.app import AppLauncher
launcher=AppLauncher(headless=True,enable_cameras=True,device="cuda:0")
app=launcher.app
env=None
try:
    import gymnasium as gym
    import torch
    import simulator.tasks
    from isaaclab_tasks.utils import parse_env_cfg
    from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine
    from leisaac.enhance.managers import StreamingRecorderManager
    from lerobot.policies.act.modeling_act import ACTPolicy
    task='HCIS-CupStacking-SingleArm-v0'
    cfg=parse_env_cfg(task,device='cuda:0',num_envs=1)
    cfg.use_joint_position_actions()
    cfg.seed=42
    assert cfg.num_rerenders_on_reset==5
    assert all(v.damping==10 for v in cfg.scene.robot.actuators.values())
    print('SIM_CONFIG_OK',torch.cuda.get_device_name(0),flush=True)
    env=gym.make(task,cfg=cfg).unwrapped
    for _ in range(20): app.update()
    with torch.inference_mode():
        for i in range(2):
            obs,_=env.reset()
            for cam in ('front','wrist'):
                frame=env.scene[cam].data.output['rgb']
                print('CAMERA',i,cam,tuple(frame.shape),frame.device,frame.float().std().item(),flush=True)
                assert tuple(frame.shape)==(1,480,640,3) and frame.float().std().item()>0
            act=torch.cat([env.scene['robot'].data.joint_pos[:,:7],torch.ones(1,1,device=env.device)],dim=1)
            env.step(act)
    print('CUP_STACKING_RESET_STEP_OK',flush=True)
finally:
    if env is not None: env.close()
    app.close()
