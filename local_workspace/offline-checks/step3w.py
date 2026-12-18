import sys,json,numpy as np,torch
sys.path.insert(0,'/home/cheng/桌面/phyai_team/offline-checks')
from fk import hand_world
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
ck='outputs/train/cup_v3_eval/checkpoints/last/pretrained_model'
pol=get_policy_class('act').from_pretrained(ck,local_files_only=True).to('cuda').eval()
pre,post=make_pre_post_processors(pol.config,pretrained_path=ck,preprocessor_overrides={'device_processor':{'device':'cuda'},'rename_observations_processor':{'rename_map':{}}},postprocessor_overrides={'device_processor':{'device':'cuda'}})
ds=LeRobotDataset('local/cup_v3_wide',root='datasets/local/cup_v3_wide')
hf=ds.hf_dataset.with_format('numpy'); A=np.stack(hf['action'])
R=[json.loads(l) for l in open('/home/cheng/桌面/phyai_team/diagnostics/cup_v3_wide.jsonl')]
pts=['carry0','carry_mid','align0','place0']
res={p:[] for p in pts}
inside=lambda b,p_: 8.80<=b[0]<=9.00 and 6.38<=b[1]<=6.58 and 9.00<=p_[0]<=9.20 and 6.38<=p_[1]<=6.58
R=[x for x in R if x.get('type')=='attempt']
print('attempts',len(R),'episodes',ds.meta.total_episodes)
sel=[e for e in range(len(R)) if inside(R[e]['start']['blue'],R[e]['start']['pink'])]
print('in eval area',len(sel))
for ep in sel:
    r=R[ep]; fr=ds.meta.episodes[ep]['dataset_from_index']; n=ds.meta.episodes[ep]['length']
    st={p['phase']:p['step']-5 for p in r['phases']}
    pink=np.array(r['phases'][-1]['pink'][:2])  # pink xy near the end (after any push)
    for name,k in zip(pts,[st[5],(st[5]+st[6])//2,st[6],st[7]]):
        it=ds[fr+k]
        obs={kk:v.unsqueeze(0) for kk,v in it.items() if kk.startswith('observation.')}
        obs['task']=[it['task']]
        with torch.inference_mode():
            ch=post(pol.predict_action_chunk(pre(obs)))[0].cpu().numpy()
        m=min(100,n-k)
        P=np.array([hand_world(ch[j]) for j in range(m)]); T=np.array([hand_world(A[fr+k+j]) for j in range(m)])
        e=np.linalg.norm(P[:,:2]-T[:,:2],axis=1); ez=np.abs(P[:,2]-T[:,2])
        res[name].append(dict(ep=ep,e0=e[0],e50=e[min(49,m-1)],eend=e[-1],ezend=ez[-1],
            pred_end=P[-1,:2],true_end=T[-1,:2],pink=pink,pred_move=np.linalg.norm(P[-1,:2]-P[0,:2]),true_move=np.linalg.norm(T[-1,:2]-T[0,:2])))
for name in pts:
    L=res[name]; f=lambda key: np.array([x[key] for x in L])*1000
    print(f'{name:9s}: xy err first {np.median(f("e0")):5.1f} | step50 {np.median(f("e50")):5.1f} | chunk end med {np.median(f("eend")):5.1f} p90 {np.percentile(f("eend"),90):5.1f} max {f("eend").max():5.1f} mm | z end med {np.median(f("ezend")):4.1f} | move pred {np.median(f("pred_move")):5.1f} true {np.median(f("true_move")):5.1f}')
    pe=np.stack([x['pred_end'] for x in L]); te=np.stack([x['true_end'] for x in L])
    for ax,nm in ((0,'x'),(1,'y')):
        sl=np.polyfit(te[:,ax],pe[:,ax],1)[0]; c=np.corrcoef(te[:,ax],pe[:,ax])[0,1]
        print(f'     chunk-end {nm}: slope pred~true {sl:.2f} corr {c:.3f}; bias {1000*np.mean(pe[:,ax]-te[:,ax]):+.1f} mm')
json.dump({k:[{kk:(vv.tolist() if hasattr(vv,'tolist') else vv) for kk,vv in x.items()} for x in v] for k,v in res.items()},open('/home/cheng/桌面/phyai_team/diagnostics/offline-carry-pred-wide.json','w'))
