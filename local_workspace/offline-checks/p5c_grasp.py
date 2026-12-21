"""Offline C6. Recompute paired C5 diagnostics, with no simulator or policy changes."""
import csv, json, math
from statistics import median
from pathlib import Path

root = Path(__file__).resolve().parents[1]
out = root/'experiment_records/p5/c6'
with (out.parent/'c5/episodes.csv').open() as f:
    ref = {(r['model'],int(r['ep'])):r for r in csv.DictReader(f)}
assert len(ref)==100

def extract(r,m,i):
    c = ref[m,i]
    trace = r['trace_full']
    t = next(e['step'] for e in r['events'] if e['event']=='close')
    assert r['attempt']==i and t==int(c['close_step']) and r['lift_step']==(int(c['lift']) if c['lift'] else None)
    assert all(a[0]==j+1 for j,a in enumerate(trace))
    assert t>100 and trace[t-1][5]<0 and trace[t-2][5]>=0
    anchor = trace[59][2]
    def pos(a):
        step,h,b,_,width,*_ = a
        x,y,z = [round((v-u)*1000,2) for v,u in zip(h,b)]
        return dict(step=step,x=x,y=y,z=z,xy=round(1000*math.dist(h[:2],b[:2]),3),
                    fixed=round(1000*math.dist(h[:2],anchor[:2]),3),
                    shift=round(1000*math.dist(b[:2],anchor[:2]),3),width=round(width*1000,2))
    d = dict(ep=i,model=m,lift=int(bool(c['lift'])),success=int(c['status']=='succeeded'))
    def sample(key,a):
        for k,v in pos(a).items():
            d[key+'_'+k]=v
    for h in [350,300,250,200,175,150,125,100,80,75,70]:
        a = next((a for a in trace[:t] if round(1000*(a[1][2]-a[2][2]),2)<=h),None)
        if a:
            sample('h'+str(h),a)
            d['lag'+str(h)]=t-a[0]
    for step in (100,200,250,300,350):
        if step<t:sample("s"+str(step),trace[step-1])
    for offset in (100,60,30,10,1,0):
        sample('pre'+str(offset) if offset else 'close',trace[t-1-offset])
    d['high']=int(d['close_z']>100)
    for k in ('close_xy','close_z','h200_xy'):
        s=c[k.split('_')[0] if k.startswith('h') else k]
        assert d.get(k)==(float(s) if s else None)
    a=next((a for a in trace[t-1:t+29] if a[4]<=.060),None)
    if a:
        sample('jaw',a)
        d['delay']=a[0]-t
    return d

data={}
for m in ('v5','c1'):
    with (root/f'physical-ai26-course-project/outputs/p5/c/{m}/diag.jsonl').open() as f:
        next(f)
        data[m]=[extract(json.loads(line),m,i) for i,line in enumerate(f)]
    assert len(data[m])==50
pairs=list(zip(data['v5'],data['c1']))
groups={'all':pairs,'low':[p for p in pairs if not any(r['high'] for r in p)]}
for key,bits,n in [('both',(1,1),21),('v5_only',(1,0),14),('c1_only',(0,1),4),('neither',(0,0),11)]:
    groups[key]=[p for p in pairs if tuple(r['lift'] for r in p)==bits]
    assert len(groups[key])==n
    for p in groups[key]:
        for r in p:r['group']=key
rows=[r for p in pairs for r in p]
fields=list(dict.fromkeys(k for r in rows for k in r))
with (out/'episodes.csv').open('w') as f:
    w=csv.DictWriter(f,fields)
    w.writeheader()
    w.writerows(rows)

def sign(pos,neg):
    n=pos+neg
    return min(1,2*sum(math.comb(n,j) for j in range(min(pos,neg)+1))/2**n)
def stats(values):
    a,b=zip(*values)
    delta=[round(y-x,6) for x,y in values]
    pos=sum(x>0 for x in delta)
    neg=sum(x<0 for x in delta)
    return dict(n=len(a),v5=median(a),c1=median(b),delta=median(delta),positive=pos,negative=neg,p=sign(pos,neg))
summary={}
for key,g in groups.items():
    s=summary[key]=dict(ids=[p[0]['ep'] for p in g],high=[sum(p[j]['high'] for p in g) for j in (0,1)])
    for k in fields:
        if k in ('ep','model','group','high'):continue
        values=[(a[k],b[k]) for a,b in g if k in a and k in b]
        if values:s[k]=stats(values)
summary["lift_test"]=stats([(a["lift"],b["lift"]) for a,b in pairs])
replay=json.loads((out/'replay.json').read_text())
index={(r['ep'],r['tag'],r['model']):r for r in replay}
assert len(replay)==len(index)==200
for tag in ('descent','late'):
    s=summary['replay_'+tag]={}
    for k in ('xy','z','close'):
        values=[tuple(index[i,tag,m][k] for m in ('v5','c1')) for i in range(50)]
        valid=[v for v in values if None not in v]
        if valid:s[k]=stats(valid)
        if k=='close':
            s['missing']=[sum(v[j] is None for v in values) for j in (0,1)]
            if tag=='late' and valid:s['abs_error']=stats([(abs(a-60),abs(b-60)) for a,b in valid])
(out/'summary.json').write_text(json.dumps(summary,indent=1,allow_nan=False)+'\n')

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
fig,axes=plt.subplots(1,3,figsize=(11,3.7),sharey=True)
keys=['s200','s250','s300','s350','pre30','close']
for ax,g,title in zip(axes,['all','v5_only','c1_only'],['All pairs','Only V5 lifted','Only C1 lifted']):
    for model,color in [('v5','#165982'),('c1','#c84920')]:
        values=[summary[g][k+'_xy'][model] for k in keys]
        ax.plot(range(4),values[:4],'-o',color=color,label=model.upper())
        ax.plot([4,5],values[4:],'-o',color=color)
    ax.axvline(3.5,color='#979797',ls=':')
    ax.set_xticks(range(6),['200','250','300','350*','−30','Close'],fontsize=9)
    ax.set_title(f"{title}  (n={len(groups[g])})",fontsize=11)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.22)
    ax.set_ylim(0,60)
axes[0].set_ylabel('Median hand–cup XY distance (mm)')
axes[0].legend(frameon=False)
fig.tight_layout(rect=[0,.1,1,1])
fig.text(.5,.035,'Left of dotted line: rollout step (*48 complete pairs overall).    Right: aligned to each policy’s first close command.',ha='center',fontsize=9)
fig.savefig(out/'approach.png',dpi=150)
