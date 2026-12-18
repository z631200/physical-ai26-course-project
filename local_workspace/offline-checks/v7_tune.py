"""Fit a 1-D second-order hand model (a = k (ref - x) - c v) to the V7 trial carry logs, replay the
recorded references, and sweep S-curve accel/decel lengths and the hand guard in closed loop.
Crude: R^2 about 0.5 and it over-predicts the measured overshoot about 2x; use only for trends.
usage (repo dir): .venv/bin/python -I ../offline-checks/v7_tune.py
"""
import json, math, sys, numpy as np
sys.path.insert(0,'/home/cheng/桌面/phyai_team')
import cup_v7_profile as prof
rs=[json.loads(l) for l in open('/home/cheng/桌面/phyai_team/diagnostics/v7trial_seed505.jsonl')][1:]
K,C=0.0049,0.0391
def sim(refs, x0, v0=0.0, k=K, c=C):
    x,v=x0,v0; out=[]
    for r in refs:
        out.append(x); a=k*(r-x)-c*v; v+=a; x+=v
    return out
# 1. replay recorded carry refs (1-D along u) and compare overshoot
print('replay of recorded carry refs: model vs measured hand past goal (mm)')
for r in rs:
    log=r['sm_log']; c=[x for x in log if x[1]==4]
    s=np.array(c[0][2:4]); g=np.array(c[-1][2:4]); L=np.linalg.norm(g-s); u=(g-s)/L
    ref=[float((np.array(x[2:4])-g)@u) for x in c]; hand=[float((np.array(x[5:7])-g)@u) for x in c]
    m=sim(ref+[0]*60, hand[0])
    print('  L=%.0f mm  model %.2f  measured %.2f'%(L*1000, max(m)*1000, max(hand)*1000))
# 2. closed loop with guard, for profile variants
def run(L, n_acc, n_dec, brake, vpk=prof.V_PEAK, k=K, c=C, extra=200):
    mv=prof.SCurveMove([0,0,0],[L,0,0], v_peak=vpk, n_acc=n_acc, n_dec=n_dec, brake_steps=brake)
    x=v=0.0; xp=None; mx=-1; n=0
    for i in range(mv.planned_steps+extra):
        hand=[x,0,0]; ref=mv.step(hand, xp)[0]; xp=hand
        a=k*(ref-x)-c*v; v+=a; x+=v; mx=max(mx,x-L); n+=1
        if mv.done and abs(v)<3e-4 and abs(x-L)<0.003 and n>mv.planned_steps: break
    return mx*1000, mv.planned_steps+mv.holds, mv.holds
print('\nclosed loop, carry model: max hand past goal mm / steps to ref done / holds, for L = 114, 230, 417 mm')
for n_acc,n_dec in [(30,45),(30,90),(40,120),(45,150),(60,180),(60,240)]:
    for brake in (0,4,8,12):
        row=[run(L/1000,n_acc,n_dec,brake) for L in (114,230,417)]
        print('  acc %3d dec %3d brake %2d: '%(n_acc,n_dec,brake)+'  '.join('%6.2f/%3d/%2d'%r for r in row))
