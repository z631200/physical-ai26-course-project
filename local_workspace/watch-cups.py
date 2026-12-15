"""Local preview of the course state machine. No dataset or repository writes."""
import argparse, subprocess, time, os, sys
from pathlib import Path
from datetime import datetime
parser=argparse.ArgumentParser()
parser.add_argument('--episodes',type=int,default=3)
parser.add_argument('--seed',type=int,default=101)
parser.add_argument('--save-only',action='store_true')
args=parser.parse_args()
if args.episodes<1: parser.error('episodes must be positive')
sys.argv=sys.argv[:1]
root=Path(__file__).resolve().parent
path=root/('cup-stacking-'+datetime.now().strftime('%Y%m%d-%H%M%S')+'.mp4')
from PIL import Image, ImageFont, ImageDraw
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
big,small=[ImageFont.truetype(font,s,index=3) for s in (26,19)]
phases=['移到藍杯上方','下降靠近藍杯','閉合夾爪','提起藍杯','移至粉紅杯上方','下降放置','鬆開並抬起手臂']
raw=['-f','rawvideo','-pixel_format','rgb24','-video_size','1280x600','-framerate','30','-i','pipe:0']
player=encoder=env=app=None
def send(frame):
    global player
    data=frame.tobytes()
    if encoder: encoder.stdin.write(data)
    if player:
        try: player.stdin.write(data)
        except BrokenPipeError:
            print('預覽視窗已關閉。繼續儲存影片。')
            player.wait()
            player=None
def draw(ep,stage,step,result=None):
    frame=Image.new('RGB',(1280,600),'#0d2030')
    pen=ImageDraw.Draw(frame)
    pen.text((22,10),f'疊杯   /   第 {ep} 回合，共 {args.episodes} 回合',font=big,fill='white')
    pen.text((455,10),result or f'{stage+1} / 7    {phases[stage]}',font=big,fill='#77edd2')
    pen.text((1015,15),f'SEED {args.seed}     {step/60:05.2f} s',font=small,fill='white')
    for x,cam,title in [(0,'front','前方相機'),(640,'wrist','腕部相機')]:
        image=env.scene[cam].data.output['rgb'][0].contiguous().cpu().numpy()
        frame.paste(Image.fromarray(image),(x,60))
        pen.text((x+20,551),title,font=small,fill='white')
    pen.text((1030,551),'State Machine  /  Isaac Sim',font=small,fill='#9ed5de')
    pen.rectangle((0,592,int(1279*step/sum(sm._events_dt)),599),fill='#50d5be')
    return frame
try:
    print('正在啟動 Isaac Sim，載入後開啟即時雙鏡頭預覽。',path)
    from isaaclab.app import AppLauncher
    launcher=AppLauncher(headless=True,enable_cameras=True,device='cuda:0')
    app=launcher.app
    import gymnasium as gym
    import torch
    import simulator.tasks
    from isaaclab_tasks.utils import parse_env_cfg
    from simulator.datagen.state_machine.cup_stacking import CupStackingStateMachine
    task='HCIS-CupStacking-SingleArm-v0'
    cfg=parse_env_cfg(task,device='cuda:0',num_envs=1)
    cfg.use_teleop_device('keyboard')
    cfg.seed=args.seed
    cfg.terminations.time_out=cfg.terminations.success=None
    cfg.recorders=None
    env=gym.make(task,cfg=cfg).unwrapped
    sm=CupStackingStateMachine()
    sm.setup(env)
    env.reset()
    sm.reset()
    child_env=os.environ.copy()
    for key in ('LD_LIBRARY_PATH','PYTHONHOME','PYTHONPATH','LD_PRELOAD'):
        child_env.pop(key,None)
    def launch(command):
        return subprocess.Popen(command,stdin=subprocess.PIPE,env=child_env)
    encoder=launch(['ffmpeg','-loglevel','error','-n',*raw,'-an','-c:v','libx264','-threads','3','-preset','veryfast','-crf','17','-pix_fmt','yuv420p','-movflags','+faststart',str(path)])
    if not args.save_only:
        player=launch(['ffplay','-loglevel','error','-window_title','Cup Stacking | Live','-an','-autoexit','-x','1152','-y','540','-probesize','32','-analyzeduration','0',*raw])
    with torch.inference_mode():
        for ep in range(1,args.episodes+1):
            if ep>1:
                env.reset()
                sm.reset()
            step=0
            while not sm.is_episode_done:
                phase=sm._event
                if sm.step_count==0: print(ep,phases[phase],flush=True)
                sm.pre_step(env)
                env.step(sm.get_action(env))
                sm.advance()
                step+=1
                if step%2==0: send(draw(ep,phase,step))
                if any(env.scene[k].data.root_pos_w[0,2].item()<0 for k in ('blue_cup','pink_cup')): break
            success=sm.check_success(env)
            delta=(env.scene['blue_cup'].data.root_pos_w-env.scene['pink_cup'].data.root_pos_w)[0].tolist()
            print('RESULT',ep,success,'blue - pink (m)',delta,flush=True)
            final=draw(ep,phase,step,'狀態機判定：'+('成功' if success else '失敗'))
            for _ in range(45): send(final)
finally:
    for proc in (encoder,player):
        if proc is not None:
            try: proc.stdin.close()
            except BrokenPipeError: pass
            try: proc.wait(timeout=8)
            except subprocess.TimeoutExpired: proc.terminate(); proc.wait()
    if encoder and encoder.returncode==0: print('SAVED',path,flush=True)
    if env is not None: env.close()
    if app is not None: app.close()
