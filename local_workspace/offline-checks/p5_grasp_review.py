"""A5 paired approach and training-prefix audit. All lengths in mm unless labelled."""
from pathlib import Path
import json
import numpy as np
import pyarrow.parquet as pq

root=Path(__file__).resolve().parents[1]
repo=root/'physical-ai26-course-project'
out=root/'experiment_records/p5/grasp_review'
names={'v5':'cup_v5_eval','hybrid':'cup_p5a_hybrid_r1'}
def attempts(path):
    a=[r for r in map(json.loads,open(path)) if r['type']=='attempt']
    assert len(a)==50
    return a

def distance(a,b):
    return round(float(np.linalg.norm(a[:2]-b[:2])),3)

def approach(a):
    c=next(e for e in a['events'] if e['event']=='close')
    t=c['step']
    trace=a['trace_full'][:t]
    hand=np.array([r[1] for r in trace])*1000
    cup=np.array([r[2] for r in trace])*1000
    rel=hand-cup
    assert trace[-1][0]==t and np.allclose(c['hand'],hand[-1]/1000)
    metrics=dict(close_step=t,close_z=round(float(rel[-1,2]),2),close_xy=distance(hand[-1],cup[-1]),
                 push_at_close=distance(cup[-1],cup[59]),close_to_lift=a['lift_step']-t if a['lift_step'] else None)
    for height in [300,250,200,175,150,125,100,80]:
        ids=np.flatnonzero(rel[:,2]<=height)
        metrics[f'h{height}']=distance(hand[ids[0]],cup[ids[0]]) if len(ids) else None
    for n in [150,100,60,30,10]:
        metrics[f'before{n}']=distance(hand[-1-n],cup[-1-n])
    return metrics

runs={}; demos={}; stats={}
for model,name in names.items():
    runs[model]=attempts(repo/f'outputs/p5/a/{model}/diag.jsonl')
    demos[model]=attempts(root/f'diagnostics/{name}.jsonl')
    phase=np.array([r['phase_steps'] for r in demos[model]])
    phase[:,0]-=5
    total=int(phase.sum())
    end=int(phase[:,:4].sum())
    assert total==json.load(open(repo/f'datasets/local/{name}/meta/info.json'))['total_frames']
    stats[model]=dict(frames=total,phase_frames=phase.sum(0).tolist(),prefix_frames=end,
                      prefix_share=end/total,expected_prefix_samples=224680*end/total)
    print(model,stats[model])
    data=pq.read_table(repo/f'datasets/local/{name}/data',columns=['action','observation.state','episode_index','frame_index'])
    idx=data['frame_index'].to_numpy()<phase[:,:4].sum(1)[data['episode_index'].to_numpy()]
    prefix=[data[k].combine_chunks().values.to_numpy().reshape(total,-1)[idx] for k in ('action','observation.state')]
    if model=='v5':
        ref=prefix
    else:
        assert all(np.array_equal(x,y) for x,y in zip(ref,prefix))
rows=[]
for i,(v,h) in enumerate(zip(runs['v5'],runs['hybrid'])):
    assert v['attempt']==h['attempt']==i
    label=('both' if h['lift_step'] else 'v5_only') if v['lift_step'] else ('hybrid_only' if h['lift_step'] else 'neither')
    rows.append(dict(ep=i,group=label,v5=approach(v),hybrid=approach(h)))
summary={}
for group in ['all','v5_only','both','neither','hybrid_only']:
    sub=[r for r in rows if group=='all' or r['group']==group]
    summary[group]={}
    for field in rows[0]['v5']:
        vals=np.array([[r[m][field] for m in names] for r in sub if all(r[m][field] is not None for m in names)])
        if not len(vals): continue
        summary[group][field]=dict(n=len(vals),median=np.median(vals,axis=0).round(2).tolist(),
                                   hybrid_larger=int((vals[:,1]>vals[:,0]).sum()))
    if group in ['all','v5_only','both']:
        print(group)
        for k,v in summary[group].items(): print(k,v['n'],v['median'],v['hybrid_larger'])
(out/'approach.json').write_text(json.dumps(dict(training=stats,groups=summary,episodes=rows),indent=1)+'\n')
