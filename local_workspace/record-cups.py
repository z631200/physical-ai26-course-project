"""Cup Stacking local recording, using the official controller and recorder."""
import argparse, os, runpy, socket, subprocess, sys, signal, time, io, re
from datetime import datetime
from pathlib import Path
from PIL import Image

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['auto','manual'])
    p.add_argument('--count',type=int)
    p.add_argument('--seed',type=int,default=101)
    p.add_argument('--name',help='New local dataset name, without owner')
    p.add_argument('--sensitivity',type=float,default=0.65)
    a=p.parse_args()
    manual=a.mode=='manual'
    count=a.count if a.count is not None else (1 if manual else 3)
    if count<1 or not 0<a.sensitivity<=2: p.error('Invalid count or sensitivity')
    name=a.name or 'cup_'+a.mode+'_'+datetime.now().strftime('%Y%m%d_%H%M%S')
    if not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_-]{0,75}',name): p.error('Invalid name')
    repo='local/'+name
    root=Path(os.environ['HF_LEROBOT_HOME'])/repo
    if root.exists(): p.error('請更換名稱，保留現有資料：'+str(root))
    print('DATASET',root,flush=True)
    sock,child=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    sock.setblocking(False)
    window=subprocess.Popen([sys.executable,str(Path(__file__).with_name('cup-window.py')),str(child.fileno()),a.mode],pass_fds=(child.fileno(),))
    child.close()
    stop=False
    def halt(*_):
        nonlocal stop
        stop=True
    def send(data):
        try: sock.send(data)
        except BlockingIOError: pass
        except (BrokenPipeError,ConnectionResetError): halt()
    def show(msg):
        nonlocal last
        send(msg.encode())
        now=time.monotonic()
        if now-last<1/24: return
        last=now
        rgb=torch.cat([env.scene[k].data.output['rgb'][0] for k in ('front','wrist')],dim=1).cpu().numpy()
        buffer=io.BytesIO()
        Image.fromarray(rgb).save(buffer,format='JPEG',quality=85)
        if buffer.tell()<185000: send(buffer.getvalue())
    def aligned():
        delta=env.scene['blue_cup'].data.root_pos_w[0]-env.scene['pink_cup'].data.root_pos_w[0]
        x,y,z=delta.tolist()
        return abs(x)<=0.02 and abs(y)<=0.02 and 0.08<=z<=0.10
    last=0
    env=app=rec=None
    try:
        task='HCIS-CupStacking-SingleArm-v0'
        sys.argv=['scripts/datagen/generate.py','--task',task,'--num_envs','1','--num_demos',str(count),'--seed',str(a.seed),'--device','cuda:0','--enable_cameras','--headless','--record','--use_lerobot_recorder','--lerobot_dataset_repo_id',repo]
        g=runpy.run_path(sys.argv[0],run_name='cup_course_helpers')
        app=g['simulation_app']
        import torch, gymnasium as gym
        cfg=g['parse_env_cfg'](task,device='cuda:0',num_envs=1)
        cfg.use_teleop_device('keyboard')
        cfg.seed=a.seed
        opts=g['args_cli']
        g['_configure_env_cfg'](cfg,opts,False,'./datasets','dataset.hdf5')
        env=gym.make(task,cfg=cfg).unwrapped
        g['_replace_recorder_manager'](env,cfg,opts)
        rec=env.recorder_manager
        if manual:
            from simulator.devices import FrankaKeyboard
            from leisaac.devices.device_base import Device
            from unittest.mock import patch
            # Only replace the Kit window subscription with focused SDL input.
            def init_input(self,env,device_type):
                self.env,self.device_type=env,device_type
            with patch.object(Device,'__init__',init_input):
                kb=FrankaKeyboard(env,sensitivity=a.sensitivity,frame='base')
        else:
            sm=g['CupStackingStateMachine']()
            sm.setup(env)
        signal.signal(signal.SIGINT,halt)
        phases=['移到藍杯上方','下降','夾取','提起','移到粉紅杯上方','放置','鬆開並抬起']
        attempt=saved=0
        held=set()
        env.reset()
        if not manual: sm.reset()
        with torch.inference_mode():
            while not stop and app.is_running():
                attempt+=1
                active=not manual
                held.clear()
                if manual:
                    kb.reset()
                    kb._delta_action[6]=1
                step=0
                success=False
                hint='按 B 開始'
                print('READY',a.mode,attempt,flush=True)
                while not stop and app.is_running():
                    end=False
                    tapped=set()
                    while True:
                        try: event=sock.recv(64).decode()
                        except BlockingIOError: break
                        except ConnectionResetError: event='exit'
                        if not event or event=='exit': halt(); break
                        if not manual: continue
                        if event=='pause':
                            active=False; held.clear(); tapped.clear(); hint='暫停中，按 B 繼續'
                        elif event=='+B': active=True
                        elif event=='+R': end=True; break
                        elif event=='+N' and active and step>5 and kb._delta_action[6]>0 and aligned():
                            success=True; end=True; break
                        elif event[0]=='-': held.discard(event[1:])
                        elif active and event[0]=='+':
                            key=event[1:]
                            if key in 'CM': kb._delta_action[6]=1 if key=='C' else -1
                            elif key in kb._POSE_KEY_DELTAS: held.add(key); tapped.add(key)
                    if stop or end: break
                    if not active:
                        show(f'手動  /  已存 {saved} 筆    ·    {hint}')
                        time.sleep(.03)
                        continue
                    then=time.monotonic()
                    if manual:
                        kb._delta_action[:6]=0
                        for key in held|tapped:
                            # Robot base is rotated +90 degrees about the world z axis.
                            kb._delta_action[:6]+=kb._POSE_KEY_DELTAS[{'A':'D','D':'A'}.get(key,key)]
                        action=torch.as_tensor(kb.get_device_state(),device=env.device,dtype=torch.float32).unsqueeze(0)
                        label='手動    '+('夾緊' if kb._delta_action[6]<0 else ('已對位，可按 N' if aligned() else '張開，待對位'))
                    else:
                        label='自動    '+phases[sm._event]
                        sm.pre_step(env)
                        action=sm.get_action(env)
                    env.step(action)
                    step+=1
                    show(f'錄製中   /   第 {attempt} 回合    ·    {label}    ·    {step/60:.1f} 秒    ·    已存 {saved} 筆')
                    if not manual:
                        sm.advance()
                        if sm.is_episode_done or g['_any_object_fell'](env,('blue_cup','pink_cup'),0.0):
                            success=sm.check_success(env); break
                    time.sleep(max(0,1/60-(time.monotonic()-then)))
                if stop or not app.is_running(): break
                show('寫入資料中，請稍候…' if success else '捨棄本回合，正在重置…')
                g['auto_terminate'](env,success)
                env.reset()
                g['auto_terminate'](env,False)
                saved=int(rec.exported_successful_episode_count)
                print('RESULT',attempt,success,'frames before skip',step,'saved',saved,flush=True)
                if not manual: sm.reset()
                if (saved if manual else attempt)>=count: break
        print('FINISHING',root,'saved',saved,flush=True)
    finally:
        try:
            if rec is not None: rec.finalize()
            if (root/'meta/info.json').exists(): print('FINALIZED',root,flush=True)
        finally:
            sock.close()
            window.wait(timeout=8)
            if env is not None: env.close()
            if app is not None: app.close()
if __name__=='__main__': main()
