"""Offline verification of the downloaded A4 or P5-W inference checkpoint."""
from pathlib import Path
import argparse, hashlib, json, math, re, subprocess
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--weighted', action='store_true', help='verify P5-W results against the A3 dataset')
weighted = parser.parse_args().weighted
base = root/'glows-results'/('p5w' if weighted else 'p5a')
name = 'cup_p5a_hybrid_r1'
run = 'cup_p5w_r1' if weighted else name
ck = base/f'physical-ai26-course-project/outputs/train/{run}/checkpoints/056170/pretrained_model'
manifest = base/f'{run}-final.sha256'
assert len(manifest.read_text().splitlines()) == 8
assert set(manifest.read_text().splitlines()) <= set((base/f'{run}.sha256').read_text().splitlines())
subprocess.run(['sha256sum','-c','--quiet',manifest],cwd=base,check=True)
cfg = json.loads((ck/'train_config.json').read_text())
p = cfg['policy']
assert [cfg[k] for k in ('steps','seed','batch_size','num_workers','log_freq','save_freq')] == [56170,123,4,4,500,11234]
assert [p[k] for k in ('chunk_size','n_action_steps','optimizer_lr','optimizer_lr_backbone')] == [100,100,1e-5,1e-5]
assert not cfg['dataset']['image_transforms']['enable'] and cfg['dataset']['repo_id']=='local/'+name
log = (base/f'{run}-train.log').read_text()
if weighted:
    digest = hashlib.sha256((root/'glows-p5w/starts.i32').read_bytes()).hexdigest()
    assert digest+'  ../starts.i32' in log
    assert 'P5W verified starts=224680 phase_counts=[58042, 38000, 7750, 38236, 42215, 13686, 6750, 20001]' in log
    assert (ck.parents[1]/'last').samefile(ck.parent)
    from safetensors import safe_open
    for step in range(11234,56171,11234):
        state = ck.parents[1]/f'{step:06d}'/'training_state'
        assert json.loads((state/'training_step.json').read_text())['step']==step
        assert json.loads((state/'optimizer_param_groups.json').read_text())
        for key in ('optimizer_state','rng_state'):
            with safe_open(state/f'{key}.safetensors',framework='np') as tensors:
                assert tensors.keys()
loss = list(map(float,re.findall(r'epch:[\d.]+ loss:(\S+)',log)))
assert len(loss)==112 and all(map(math.isfinite,loss)) and 'End of training' in log
ds=LeRobotDataset('local/'+name,root=root/'physical-ai26-course-project/datasets/local'/name)
assert (ds.meta.total_episodes,ds.meta.total_frames)==(50,48781)
pol=get_policy_class('act').from_pretrained(ck,local_files_only=True).cpu().eval()
device={'device_processor':{'device':'cpu'}}
pre,post=make_pre_post_processors(pol.config,pretrained_path=ck,preprocessor_overrides=device,postprocessor_overrides=device)
print('loss',len(loss),loss[0],loss[-1])
for ep in (0,25,49):
    item=ds[ds.meta.episodes[ep]['dataset_from_index']]
    assert item['frame_index'].item()==0 and item['episode_index'].item()==ep
    obs={k:v.unsqueeze(0) for k,v in item.items() if k.startswith('observation.')}
    obs['task']=[item['task']]
    with torch.inference_mode():
        chunk=post(pol.predict_action_chunk(pre(obs)))
    assert tuple(chunk.shape)==(1,100,8) and torch.isfinite(chunk).all()
    print(ep,tuple(chunk.shape),'finite PASS')
