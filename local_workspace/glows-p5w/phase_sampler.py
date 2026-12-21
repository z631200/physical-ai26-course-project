"""P5-W single-GPU ACT sampler. The manifest controls start indices only."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

BASE = Path(__file__).resolve().parent
DATA = 'cup_p5a_hybrid_r1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_plan():
    plan = json.loads((BASE/'plan.json').read_text())
    raw = (BASE/'starts.i32').read_bytes()
    require(hashlib.sha256(raw).hexdigest()==plan['sha256'], 'schedule digest')
    starts = np.frombuffer(raw,dtype='<i4').astype(np.int64)
    require(len(starts)==plan['count']==224680 and plan['seed']==123,'schedule size/seed')
    target = np.array(plan['v5'])
    lengths = np.array(plan['hybrid'])
    require(target.shape==lengths.shape==(50,8) and np.all(target>0),'phase layout')
    require(np.all(np.delete(target-lengths,4,axis=1)==0) and np.all(target[:,4]<lengths[:,4]),'only carry may vary')
    require(target.sum()==44935 and lengths.sum()==48781,'frame totals')
    require(starts.min()>=0 and starts.max()<lengths.sum(),'out-of-range start')
    labels = np.repeat(np.arange(400),lengths.ravel())
    size = int(target.sum())
    for i in range(5):
        part = starts[i*size:(i+1)*size]
        require(len(np.unique(part))==size,'duplicate start within a full pass')
        require(np.array_equal(np.bincount(labels[part],minlength=400),target.ravel()),'per-episode quotas')
    require(len(np.unique(starts[5*size:]))==5,'duplicate in remainder')
    return starts, labels%8, lengths, target


class PhaseSchedule:
    def __init__(self, dataset, cfg, processes, step):
        require(processes==1 and cfg.batch_size==4 and cfg.seed==123,'single GPU, batch 4, seed 123 required')
        require(cfg.steps in (20,56170) and 0<=step<cfg.steps,'invalid step range')
        require(cfg.policy.chunk_size==cfg.policy.n_action_steps==100,'ACT chunk settings')
        require(cfg.dataset.repo_id=='local/'+DATA and not cfg.dataset.streaming and cfg.dataset.episodes is None,
                'expected full A3 dataset')
        starts, labels, lengths, _ = read_plan()
        require(len(dataset)==48781 and dataset.meta.total_episodes==50,'dataset size')
        require(np.array_equal(np.asarray(dataset.meta.episodes['length']),lengths.sum(1)),'episode lengths')
        self.indices = starts[step*4:cfg.steps*4]
        self.labels = labels
        self.seen = 0
        self.pending = []

    def __iter__(self):
        return iter(self.indices.tolist())

    def __len__(self):
        return len(self.indices)

    def observe(self, batch):
        # Verify consumed indices after Accelerate, independently of worker prefetch.
        self.pending.append(batch['index'].detach().reshape(-1).clone())
        if len(self.pending)==500 or self.seen+4*len(self.pending)==len(self):
            observed = torch.cat(self.pending).cpu().numpy()
            stop = self.seen + len(observed)
            require(len(observed)==4*len(self.pending) and np.array_equal(observed,self.indices[self.seen:stop]),
                    'loader changed the planned sample order')
            self.seen = stop
            self.pending.clear()
            if self.seen==len(self):
                counts = np.bincount(self.labels[self.indices],minlength=8)
                print(f'P5W verified starts={self.seen} phase_counts={counts.tolist()}',flush=True)
