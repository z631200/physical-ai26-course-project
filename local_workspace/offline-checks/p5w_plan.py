"""Build an immutable index schedule from the two A3-aligned training sets."""
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'glows-p5w'
SEED = 123
COUNT = 56170 * 4


def load(name):
    records = [r for r in map(json.loads, (ROOT/f'diagnostics/{name}.jsonl').open()) if r['type']=='attempt']
    dataset = ROOT/'physical-ai26-course-project/datasets/local'/name
    table = pq.read_table(dataset/'data', columns=['index','episode_index','frame_index','action','observation.state'])
    assert len(records)==50 and np.array_equal(table['index'].to_numpy(),np.arange(len(table)))
    lengths = []
    for ep,r in enumerate(records):
        assert r['attempt']==ep+1 and r['saved_this']
        phase = [v[1] for v in r['sm_log']]
        assert phase == np.repeat(np.arange(8),r['phase_steps']).tolist()
        lengths.append(np.bincount(phase[5:],minlength=8).tolist())
    sizes = np.sum(lengths,axis=1)
    assert np.array_equal(table['episode_index'].to_numpy(),np.repeat(np.arange(50),sizes))
    assert np.array_equal(table['frame_index'].to_numpy(),np.concatenate([np.arange(n) for n in sizes]))
    phase_ids = np.repeat(np.tile(np.arange(8),50),np.ravel(lengths))
    prefix = [table[k].combine_chunks().values.to_numpy().reshape(len(table),-1)[phase_ids<4]
              for k in ('action','observation.state')]
    return lengths, prefix, [r['start'] for r in records]


def build():
    v5, ref, starts = load('cup_v5_eval')
    hybrid, actual, other = load('cup_p5a_hybrid_r1')
    assert starts==other and all(np.array_equal(a,b) for a,b in zip(ref,actual))
    assert np.sum(v5)==44935 and np.sum(hybrid)==48781
    rng = random.Random(SEED)
    indices = []
    while len(indices)<COUNT:
        pool = []
        offset = 0
        for target,original in zip(v5,hybrid):
            for phase,(quota,length) in enumerate(zip(target,original)):
                assert 0<quota<=length and (phase==4 or quota==length)
                span = range(offset, offset+length)
                pool.extend(span if quota==length else rng.sample(span,quota))
                offset += length
        rng.shuffle(pool)
        indices.extend(pool)
    raw = np.array(indices[:COUNT],dtype='<i4').tobytes()
    (DEST/'starts.i32').write_bytes(raw)
    plan = dict(seed=SEED, count=COUNT, v5=v5, hybrid=hybrid, sha256=hashlib.sha256(raw).hexdigest())
    (DEST/'plan.json').write_text(json.dumps(plan,indent=1)+'\n')
    print('Verified paired starts, saved indices, phases and common prefix.',plan['sha256'])


if __name__ == '__main__':
    build()
