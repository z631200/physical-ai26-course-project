"""C7 crossed predictions. Each scene, not each camera/model, is one paired unit."""
import sys,json,csv,math
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
from fk import hand_world
root=Path(__file__).resolve().parents[1]
base=root/'physical-ai26-course-project/outputs/p5/c7'
out=root/'experiment_records/p5/c7'
models=['v5','c1']
rows=[]
checks=[]
scenes=[]
outcomes={}
def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def distance(a,b):
    return np.linalg.norm((np.asarray(a)-b)[:2])*1000
def close(x):
    idx=np.flatnonzero(x[:,7]<0)
    return int(idx[0])+1 if len(idx) else None

for j,src in enumerate(models):
    d=base/src
    header,*episodes=read(d/'official.jsonl')
    episodes=[a for a in episodes if a['type']=='episode']
    assert header['seed']==20261229 and header['episode_length_s']==20 and header['num_envs']==1
    scenes.append([(a['factors'],a['instruction']) for a in episodes])
    diag=read(d/'diag.jsonl')[1:]
    assert len(diag)==len(episodes)==20
    pred=np.load(out/f'{src}_pred.npy')
    assert pred.shape==(20,2,2,100,8) and np.isfinite(pred).all()
    outcomes[src]=[]
    for i,(r,a) in enumerate(zip(diag,episodes)):
        assert r['attempt']==a['episode']==i
        assert (r['rollout_status']=='succeeded')==(a['status']=='succeeded')
        tr=r['trace_full']
        assert all(s[0]==ii+1 for ii,s in enumerate(tr))
        t=next(e['step'] for e in r['events'] if e['event']=='close')
        assert t>300
        outcomes[src].append(dict(ep=i,lift=int(r['lift_step'] is not None),success=int(a['status']=='succeeded'),
            close=t,xy=distance(tr[t-1][1],tr[t-1][2]),z=1000*(tr[t-1][1][2]-tr[t-1][2][2])))
        outcomes[src][-1].update(
            before_mm=distance(tr[t-2][2],tr[299][2]),
            after_mm=distance(tr[t+9][2],tr[299][2]),
            move_mm=distance(tr[t+9][2],tr[t-2][2]),label=r['label'])
        actions=np.load(d/f'{i:02}_actions.npy')
        for k,tick in enumerate([200,300]):
            anchor=np.array(tr[tick-1][2])
            q=np.load(d/f'{i:02}_{tick}.npz')['joint_pos']
            state_err=np.linalg.norm(hand_world(q)-tr[tick-1][1])*1000
            actual=actions[k*100:k*100+100]
            assert close(actual)==(t-tick if tick<t<=tick+100 else None)
            replay=pred[i,k,j]
            err=abs(actual-replay)
            fk_max=max(np.linalg.norm(hand_world(x)-hand_world(y))*1000 for x,y in zip(actual,replay))
            checks.append(dict(src=src,ep=i,tick=tick,state_mm=state_err,arm_rad=err[:,:7].max(),
                grip=err[:,7].max(),fk_mm=fk_max,actual_close=close(actual),replay_close=close(replay)))
            assert state_err<0.15 and fk_max<0.5
            for h in [50,100]:
                s=tr[tick+h-1]
                row=dict(ep=i,src=src,tick=tick,h=h,start=distance(tr[tick-1][1],anchor),
                        actual=distance(s[1],anchor),moving=distance(s[1],s[2]),cup_shift=distance(s[2],anchor),
                        actual_z=1000*(s[1][2]-anchor[2]),lift=outcomes[src][-1]['lift'])
                for model,chunk in zip(models,pred[i,k]):
                    target=hand_world(chunk[h-1])
                    row[model]=distance(target,anchor)
                    row[model+'_z']=1000*(target[2]-anchor[2])
                    row[model+'_close']=close(chunk)
                rows.append(row)
assert scenes[0]==scenes[1] and len(set(map(str,scenes[0])))==20
def save(name,data):
    with (out/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
save('cross.csv',rows)
save('checks.csv',checks)
save('outcomes.csv',[dict(model=m,**a) for m in models for a in outcomes[m]])
def stats(x):
    x=np.array(x)
    pos=int((x>0).sum())
    neg=int((x<0).sum())
    n=pos+neg
    return dict(median=float(np.median(x)),mean=float(np.mean(x)),pos=pos,neg=neg,
                sign_p=min(1,2*sum(math.comb(n,u) for u in range(min(pos,neg)+1))/2**n))
summary={'n':20,'outcomes':{},'checks':{k:float(max(r[k] for r in checks)) for k in ['state_mm','arm_rad','grip','fk_mm']}}
summary['checks']['different_close']=sum(r['actual_close']!=r['replay_close'] for r in checks)
for m,group in outcomes.items():
    summary['outcomes'][m]={k:stats([a[k] for a in group]) for k in ('xy','z','close','lift','success','before_mm','after_mm','move_mm')}
for key in ('lift','success'):
    summary[key+'_pairs']={bits:[i for i in range(20) if ''.join(str(outcomes[m][i][key]) for m in models)==bits] for bits in ('11','10','01','00')}
effects=[]
for tick in [200,300]:
    for h in [50,100]:
        subset=[r for r in rows if r['tick']==tick and r['h']==h]
        def vec(src,name):
            return np.array([r[name] for r in subset if r['src']==src])
        a,b,c,d=[vec(s,m) for s in models for m in models]
        s=summary[f'{tick}_{h}']={}
        for src in models:
            s[src]={key:float(np.median(vec(src,key))) for key in ['start','actual','moving','cup_shift','actual_z','v5','c1','v5_z','c1_z']}
            s[src]['close_counts']=[sum(x is not None and x<=h for x in vec(src,m+'_close')) for m in models]
        # Midpoint decomposition of the observed diagonal contrast d-a.
        metrics=dict(on_v5=b-a,on_c1=d-c,model=(b-a+d-c)/2,source=(c-a+d-b)/2,interaction=d-c-b+a,
                     diagonal=d-a,actual=vec('c1','actual')-vec('v5','actual'),moving=vec('c1','moving')-vec('v5','moving'))
        assert np.allclose(metrics['model']+metrics['source'],d-a)
        for name,x in metrics.items():s[name]=stats(x)
        for i in range(20):
            effects.append(dict(tick=tick,h=h,ep=i,**{key:x[i] for key,x in metrics.items()}))
save('effects.csv',effects)
lost=summary['lift_pairs']['10']
for m in models:
    summary['outcomes'][m]['lost']={k:stats([outcomes[m][i][k] for i in lost]) for k in ['before_mm','after_mm','move_mm']}
for tick in (200,300):
    for h in (50,100):
        subset=[r for r in effects if r['ep'] in lost and r['tick']==tick and r['h']==h]
        summary[f'{tick}_{h}']['lost']={k:stats([r[k] for r in subset]) for k in ('model','source','actual')}
assert all(r['actual_close']==r['replay_close'] or
           (r['actual_close'] and r['replay_close'] and abs(r['actual_close']-r['replay_close'])==1) for r in checks)

(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
print(summary['checks'],summary['lift_pairs'],summary['success_pairs'])
# Descriptive check on archived C5 without modifying the formal records.
archive=[]
for m in models:
    for a in read(base.parent/'c'/m/'diag.jsonl')[1:]:
        t=next(e['step'] for e in a['events'] if e['event']=='close')
        tr=a['trace_full']
        archive.append(dict(model=m,ep=a['attempt'],lift=int(a['lift_step'] is not None),
            move_mm=distance(tr[t+9][2],tr[t-2][2])))
assert len(archive)==100
save('c5_motion.csv',archive)
