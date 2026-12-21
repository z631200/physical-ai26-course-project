"""CPU-only preflight, no policy updates. Run from this bundle's course directory."""
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import torch
from accelerate import Accelerator
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from phase_sampler import DATA, PhaseSchedule, read_plan, require


def main():
    starts, labels, lengths, target = read_plan()
    cfg = SimpleNamespace(batch_size=4,seed=123,steps=56170,policy=SimpleNamespace(chunk_size=100,n_action_steps=100),
                          dataset=SimpleNamespace(repo_id='local/'+DATA,streaming=False,episodes=None))
    dataset = LeRobotDataset(cfg.dataset.repo_id, root=Path('datasets/local')/DATA,
                             delta_timestamps={'action':[i/60 for i in range(100)]}, video_backend='torchcodec')
    full = PhaseSchedule(dataset,cfg,1,0)
    require(np.array_equal(list(full),starts),'schedule mismatch')
    for step in range(11234,56170,11234):
        resumed = PhaseSchedule(dataset,cfg,1,step)
        require(np.array_equal(list(resumed),starts[step*4:]),'resume mismatch')
    # Exercise the full consumption audit, without decoding the same videos five times.
    for batch in torch.from_numpy(starts.copy()).reshape(-1,4):
        full.observe({'index':batch})
    require(full.seen==224680,'incomplete full audit')
    cfg.steps=20
    broken = PhaseSchedule(dataset,cfg,1,0)
    try:
        for _ in range(20):
            broken.observe({'index':torch.zeros(4,dtype=torch.long)})
    except ValueError as error:
        require('sample order' in str(error),'unexpected failure')
    else:
        raise AssertionError('wrong indices accepted')
    sampler = PhaseSchedule(dataset,cfg,1,0)
    accelerator = Accelerator(cpu=True)
    loader = torch.utils.data.DataLoader(dataset,batch_size=4,num_workers=4,sampler=sampler,shuffle=False,
                                         prefetch_factor=2,drop_last=False)
    for batch in accelerator.prepare(loader):
        sampler.observe(batch)
        require(batch['action'].shape==(4,100,8) and torch.isfinite(batch['action']).all(),'action shape')
        require(batch['observation.state'].shape==(4,9),'state shape')
        for camera in ('front','wrist'):
            im=batch['observation.images.'+camera]
            require(im.shape==(4,3,480,640) and torch.isfinite(im).all(),'camera shape')
    require(sampler.seen==80,'incomplete CPU smoke loader')
    ends=np.cumsum(lengths.sum(1))
    for last in (int(ends[0])-1,int(ends[24])-1,int(ends[49])-1):
        item=dataset[last]
        require(item['action_is_pad'].sum().item()==99,'cross-episode labels')
    counts=np.bincount(labels[starts],minlength=8)
    print(json.dumps(dict(status='PASS',frames=len(dataset),episodes=50,starts=len(starts),
          distinct=len(np.unique(starts)),original=lengths.sum(0).tolist(),target=target.sum(0).tolist(),
          actual=counts.tolist(),prefix_share=counts[:4].sum()/len(starts),carry_share=counts[4]/len(starts),
          decoded_starts=80,checked_episode_ends=3,resume_offsets=4,corrupt_order_rejected=True)))


if __name__=='__main__':
    main()
