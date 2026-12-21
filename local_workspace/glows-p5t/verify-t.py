"""Verify complete outputs on VM or in a downloaded backup. No updates."""
import json, math, re, sys
from pathlib import Path
from safetensors.torch import load_file
import torch

if not __debug__:
    raise SystemExit('Enable assertions')
run=sys.argv[1]
steps,freq={'p5t_smoke':([56190],5),'cup_p5t_r1':([112340,168510,224680],500)}[run]
base=Path('physical-ai26-course-project/outputs/train')/run/'checkpoints'
log=Path(run+'-train.log').read_text()
assert 'End of training' in log and log.count('RESTORE PASS step=56170 AdamW=153')==1
assert list(map(int,re.findall(r'Checkpoint policy after step (\d+)',log)))==steps
loss=list(map(float,re.findall(r'epch:[\d.]+ loss:(\S+)',log)))
assert len(loss)==steps[-1]//freq-56170//freq and all(map(math.isfinite,loss))
assert sorted(x.name for x in base.iterdir())==[f'{s:06d}' for s in steps]+['last']
for step in steps:
    c=base/f'{step:06d}'
    p=c/'pretrained_model'
    t=c/'training_state'
    cfg=json.loads((p/'train_config.json').read_text())
    assert cfg['resume'] and cfg['steps']==steps[-1] and cfg['job_name']==run
    assert cfg['dataset']['repo_id']=='local/cup_v5_eval'
    assert json.loads((t/'training_step.json').read_text())['step']==step
    assert json.loads((t/'optimizer_param_groups.json').read_text())
    assert 'torch_cuda_rng_state' in load_file(t/'rng_state.safetensors')
    opt=load_file(t/'optimizer_state.safetensors')
    assert len(opt)==459 and [v.item() for k,v in opt.items() if k.endswith('/step')]==[step]*153
    assert all(torch.isfinite(v).all() for v in opt.values())
    del opt
    assert all(torch.isfinite(v).all() for v in load_file(p/'model.safetensors').values())
    for name in ('config.json','policy_preprocessor.json','policy_postprocessor.json'):
        assert json.loads((p/name).read_text())
    for f in ('policy_preprocessor_step_3_normalizer_processor','policy_postprocessor_step_0_unnormalizer_processor'):
        assert load_file(p/(f+'.safetensors'))
    assert len(list(p.iterdir()))==7 and len(list(t.iterdir()))==4
assert (base/'last').samefile(c)
print('CHECKPOINTS PASS',steps,'loss records',len(loss))
