"""Replay the 200/300 observations with each model's own frozen transforms."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

torch.manual_seed(505)
root=Path(__file__).resolve().parents[1]
base=root/'physical-ai26-course-project/outputs/p5/c7'
out=root/'experiment_records/p5/c7'
models=('v5','c1')
policies={}
for model in models:
    path=base/model/'pretrained_model'
    pol=get_policy_class('act').from_pretrained(path,local_files_only=True,strict=True).cpu().eval()
    assert pol.config.chunk_size==pol.config.n_action_steps==100 and pol.config.temporal_ensemble_coeff is None
    device={'device_processor':{'device':'cpu'}}
    pre,post=make_pre_post_processors(pol.config,pretrained_path=path,preprocessor_overrides=device,postprocessor_overrides=device)
    policies[model]=(pol,pre,post)

def predict(record,task):
    assert record['joint_pos'].shape==(9,) and np.isfinite(record['joint_pos']).all()
    result=[]
    for model,(pol,pre,post) in policies.items():
        obs={'task':task,'observation.state':torch.tensor(record['joint_pos'])[None]}
        for cam in ('front','wrist'):
            x=record[cam]
            assert x.shape==(480,640,3) and x.dtype==np.uint8 and x.std()>1
            obs['observation.images.'+cam]=(torch.tensor(x).permute(2,0,1).float()/255).contiguous()[None]
        pred=post(pol.predict_action_chunk(pre(obs)))[0].numpy()
        assert pred.shape==(100,8) and np.isfinite(pred).all()
        result.append(pred)
    return np.stack(result)

with torch.inference_mode():
    for j,src in enumerate(models):
        if len(sys.argv)>1 and src not in sys.argv[1:]:continue
        d=base/src
        episodes=[a for a in map(json.loads,(d/'official.jsonl').read_text().splitlines()) if a['type']=='episode']
        assert len(episodes)==20
        chunks=[]
        for i,a in enumerate(episodes):
            assert a['episode']==i
            actual=np.load(d/f'{i:02}_actions.npy')
            assert actual.shape==(200,8)
            for k,t in enumerate([200,300]):
                with np.load(d/f'{i:02}_{t}.npz') as record:
                    pred=predict(record,a['instruction'])
                err=abs(pred[j]-actual[100*k:100*k+100])
                print(src,i,t,'own replay max error',err.max(),flush=True)
                assert err[:,:7].max()<0.001 and err[:,7].max()<0.05
                chunks.append(pred)
        np.save(out/f'{src}_pred.npy',np.array(chunks).reshape(20,2,2,100,8))
