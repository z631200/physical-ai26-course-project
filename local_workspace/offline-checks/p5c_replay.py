"""Compare both ACT checkpoints on identical recorded inputs, without simulation."""
from pathlib import Path
import json
import sys
import torch
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
sys.path.insert(0, str(Path(__file__).parent))
from fk import hand_world

torch.manual_seed(505)
root = Path(__file__).resolve().parents[1]
repo = root/'physical-ai26-course-project'
names = {'v5':'cup_v5_eval','c1':'cup_p5c_recovery'}
policies = {}
for key,name in names.items():
    base = repo if key=='v5' else root/'glows-results/p5c'/repo.name
    path = base/f'outputs/train/{name}/checkpoints/056170/pretrained_model'
    pol = get_policy_class('act').from_pretrained(path,local_files_only=True,strict=True).cpu().eval()
    device = {'device_processor':{'device':'cpu'}}
    pre,post=make_pre_post_processors(pol.config,pretrained_path=path,preprocessor_overrides=device,postprocessor_overrides=device)
    policies[key]=(pol,pre,post)

rows=[]
with torch.inference_mode():
    for src,name in [('v5', names['v5'])]:
        ds=LeRobotDataset('local/'+name,root=repo/'datasets/local'/name)
        demos=[a for a in map(json.loads,open(root/f'diagnostics/{name}.jsonl')) if a['type']=='attempt']
        for ep,a in enumerate(demos):
            start=ds.meta.episodes[ep]['dataset_from_index']
            close=next(e['step'] for e in a['events'] if e['event']=='close')-6
            for tag,frame in [('descent',a['phase_steps'][0]-5),('late',close-60)]:
                item=ds[start+frame]
                assert int(item['episode_index'])==ep and int(item['frame_index'])==frame
                expert=np.asarray(ds.hf_dataset[start+frame:start+frame+100]['action'])
                assert tag!='late' or np.flatnonzero(expert[:,7]<0)[0]==60
                target=hand_world(expert[59])
                for model,(policy,pre,post) in policies.items():
                    obs={k:v.unsqueeze(0) for k,v in item.items() if k.startswith('observation.')}
                    obs['task']=[item['task']]
                    pred=post(policy.predict_action_chunk(pre(obs)))[0].numpy()
                    assert pred.shape == (100,8) and np.isfinite(pred).all()
                    delta=1000*(hand_world(pred[59])-target)
                    idx=np.flatnonzero(pred[:,7]<0)
                    rows.append(dict(src=src,ep=ep,tag=tag,model=model,xy=float(np.linalg.norm(delta[:2])),
                                     z=float(delta[2]),close=int(idx[0]) if len(idx) else None))
            if ep%10==0: print(src,ep,flush=True)
        for tag in ['descent','late']:
            for m in names:
                sub=[r for r in rows if r['src']==src and r['model']==m and r['tag']==tag]
                print(src,tag,m,'xy,z,close',np.median([r['xy'] for r in sub]),np.median([r['z'] for r in sub]),
                      np.median([r['close'] if r['close'] is not None else 100 for r in sub]),flush=True)
(root/'experiment_records/p5/c6/replay.json').write_text(json.dumps(rows,indent=1)+'\n')
