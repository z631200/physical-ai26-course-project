"""Validate a V5 continuation without gradients. fit requires explicit GPU launcher."""
import sys, json
from importlib.metadata import version
from pathlib import Path
import torch, torchvision, torchcodec
from safetensors.torch import load_file
from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.scripts import lerobot_train as train
from lerobot.utils.random_utils import serialize_rng_state

SOURCE = Path('outputs/train/cup_v5_eval/checkpoints/056170')
START = 56170
restore = train.load_training_state

def checked_restore(path, optimizer, scheduler):
    assert Path(path).resolve() == SOURCE.resolve()
    step, opt, sched = restore(path, optimizer, scheduler)
    assert step == START and sched is None and isinstance(opt, torch.optim.AdamW)
    assert len(opt.state)==153 and all(g['lr']==1e-5 for g in opt.param_groups)
    for p, s in opt.state.items():
        assert s['step'].item()==START
        for key in ('exp_avg','exp_avg_sq'):
            assert s[key].shape==p.shape and torch.isfinite(s[key]).all()
    saved=load_file(path/'training_state/rng_state.safetensors')
    assert saved['torch_cuda_rng_state'].numel()>0
    actual=serialize_rng_state()
    assert all(torch.equal(v.cpu(), saved[k]) for k,v in actual.items())
    if torch.cuda.is_available():
        assert 'torch_cuda_rng_state' in actual
    print('RESTORE PASS step=56170 AdamW=153 rng=',sorted(actual),flush=True)
    return step,opt,sched

@parser.wrap()
def check(cfg: TrainPipelineConfig):
    cfg.validate()
    assert cfg.resume and cfg.checkpoint_path==SOURCE
    assert cfg.policy.pretrained_path==SOURCE/'pretrained_model'
    assert (cfg.dataset.repo_id,str(cfg.dataset.root))==('local/cup_v5_eval','datasets/local/cup_v5_eval')
    assert not cfg.dataset.image_transforms.enable and not cfg.policy.push_to_hub and not cfg.wandb.enable
    assert (cfg.seed,cfg.batch_size,cfg.num_workers,cfg.policy.chunk_size,cfg.policy.n_action_steps)==(123,4,4,100,100)
    assert cfg.policy.temporal_ensemble_coeff is None and cfg.scheduler is None and cfg.save_checkpoint
    assert (cfg.steps,cfg.save_freq,cfg.log_freq,cfg.job_name) in [
        (56190,56190,5,'p5t_smoke'), (224680,56170,500,'cup_p5t_r1')]
    assert cfg.output_dir==Path('outputs/train')/cfg.job_name
    assert version('lerobot')=='0.4.4' and torch.__version__=='2.7.0+cu128'
    assert sys.version_info[:2]==(3,11) and torchvision.__version__=='0.22.0+cu128' and version('torchcodec')=='0.5'
    print('CONFIG PASS',cfg.output_dir,cfg.steps,cfg.save_freq,cfg.log_freq,flush=True)
    if mode=='config':
        return
    if mode=='fit':
        assert cfg.policy.device=='cuda' and torch.cuda.device_count()==1
        train.load_training_state=checked_restore
        return train.train(cfg)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cfg.policy.device=device
    ds=train.make_dataset(cfg)
    assert (ds.num_episodes,ds.num_frames)==(50,44935)
    policy=train.make_policy(cfg=cfg.policy,ds_meta=ds.meta,rename_map=cfg.rename_map)
    policy.eval()
    opt,sched=train.make_optimizer_and_scheduler(cfg, policy)
    checked_restore(cfg.checkpoint_path,opt,sched)
    dev={'device_processor':{'device':device}}
    pre,post=train.make_pre_post_processors(policy.config,pretrained_path=cfg.policy.pretrained_path,
        preprocessor_overrides=dev,postprocessor_overrides=dev)
    with torch.inference_mode():
        for ep in (0,25,49):
            item=ds[ds.meta.episodes[ep]['dataset_from_index']]
            assert item['episode_index'].item()==ep and item['frame_index'].item()==0
            assert tuple(item['action'].shape)==(100,8)
            obs={k:v.unsqueeze(0) for k,v in item.items() if k.startswith('observation.')}
            obs['task']=[item['task']]
            y=post(policy.predict_action_chunk(pre(obs)))
            assert tuple(y.shape)==(1,100,8) and torch.isfinite(y).all()
            print('INFERENCE PASS',device,ep,tuple(y.shape))
    print('OFFLINE CHECK PASS',torch.__version__,version('lerobot'))

if __name__=='__main__':
    mode=sys.argv.pop(1)
    if mode not in ('config','check','fit') or not __debug__:
        raise SystemExit('Expected config, check or fit with Python assertions enabled')
    check()
