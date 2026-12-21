"""Run from the workspace after downloading the P5-T result."""
import os, subprocess, sys
from pathlib import Path
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class,make_pre_post_processors

ws=Path(__file__).resolve().parents[1]
base=ws/'glows-results/p5t'
run='cup_p5t_r1'
manifest=base/f'{run}.sha256'
if not __debug__ or len(set(manifest.read_text().splitlines()))!=34:
    raise SystemExit('Expected 34 backup files and assertions enabled')
paths={line[66:] for line in manifest.read_text().splitlines()}
saved=base/'physical-ai26-course-project/outputs/train'/run/'checkpoints'
expected={str(f.relative_to(base)) for f in saved.glob('[0-9]*/*/*') if f.is_file()}
assert paths==expected|{run+'-train.log'}
subprocess.run(['sha256sum','-c','--quiet',manifest.name],cwd=base,check=True)
subprocess.run([sys.executable,'-I',ws/'glows-p5t/verify-t.py',run],cwd=base,check=True)
ds=LeRobotDataset('local/cup_v5_eval',root=ws/'physical-ai26-course-project/datasets/local/cup_v5_eval')
dev={'device_processor':{'device':'cpu'}}
for step in (112340,168510,224680):
    p=saved/str(step)/'pretrained_model'
    model=get_policy_class('act').from_pretrained(p,local_files_only=True).cpu().eval()
    assert model.config.chunk_size==model.config.n_action_steps==100 and model.config.temporal_ensemble_coeff is None
    pre,post=make_pre_post_processors(model.config,pretrained_path=p,preprocessor_overrides=dev,postprocessor_overrides=dev)
    with torch.inference_mode():
        for ep in (0,25,49):
            item=ds[ds.meta.episodes[ep]['dataset_from_index']]
            obs={k:v.unsqueeze(0) for k,v in item.items() if k.startswith('observation.')}
            obs['task']=[item['task']]
            y=post(model.predict_action_chunk(pre(obs)))
            assert tuple(y.shape)==(1,100,8) and torch.isfinite(y).all()
    print(step,'CPU inference PASS')
print('FULL BACKUP PASS')
