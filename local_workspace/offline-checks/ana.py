import json,sys,math,statistics as S
def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]
demo=[r for r in load('diagnostics/cup_v3_eval.jsonl') if r.get('type')=='attempt']
def ev(r,name):
    return [e for e in r['events'] if e.get('event')==name]
print('DEMO n=',len(demo))
cl=[ev(r,'close')[0]['step'] for r in demo if ev(r,'close')]
li=[r['lift_step'] for r in demo if r['lift_step']]
re=[r['release_step'] for r in demo if r['release_step']]
st=[r['steps'] for r in demo]
for n,v in [('close',cl),('lift',li),('release',re),('steps',st)]:
    print(f' {n}: min {min(v)} med {S.median(v)} max {max(v)}')
# demo grasp xy offset hand-blue at close
off=[math.dist(ev(r,'close')[0]['hand'][:2],ev(r,'close')[0]['blue'][:2]) for r in demo if ev(r,'close')]
print(' demo hand-blue xy at close (mm): med %.1f max %.1f'%(1000*S.median(off),1000*max(off)))
dz=[ev(r,'close')[0]['hand'][2]-ev(r,'close')[0]['blue'][2] for r in demo if ev(r,'close')]
print(' demo hand-blue z at close (mm): min %.1f max %.1f'%(1000*min(dz),1000*max(dz)))
for p in sys.argv[1:]:
    print('==',p)
    for r in load(p):
        if r.get('type')!='attempt': continue
        tr=r['trace_full']
        evs=[(e.get('event'),e['step'],round(1000*math.dist(e['hand'][:2],e['blue'][:2]),1),round(1000*(e['hand'][2]-e['blue'][2]),1)) for e in r['events']]
        print(f" ep{r['attempt']} label={r['label']} steps={r['steps']} flags={r['flags']}")
        print('   events(name,step,hand-blue xy mm,hand-blue z mm):',evs)
        b0=r['start']['blue']; p0=r['start']['pink']
        print('   start blue',b0,'pink',p0)
        # hand speed per 100 steps and action delta
        for k in range(0,len(tr),100):
            seg=tr[k:k+100]
            if len(seg)<2: break
            mv=math.dist(seg[0][1],seg[-1][1])
            print(f"   {seg[0][0]:4d}-{seg[-1][0]:4d} hand {seg[-1][1]} move {1000*mv:6.1f}mm grip {seg[-1][5]:+.0f} width {seg[-1][4]:.3f} blue {seg[-1][2]} lead {max(s[6] for s in seg):.3f}")
