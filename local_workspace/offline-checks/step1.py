import sys,json,numpy as np
sys.path.insert(0,'/home/cheng/桌面/phyai_team/offline-checks')
from fk import hand_world
from lerobot.datasets.lerobot_dataset import LeRobotDataset
ds=LeRobotDataset('local/cup_v3_eval',root='datasets/local/cup_v3_eval')
hf=ds.hf_dataset.with_format('numpy')
S=np.stack(hf['observation.state']); A=np.stack(hf['action']); EI=np.array(hf['episode_index'])
R=[json.loads(l) for l in open('/home/cheng/桌面/phyai_team/diagnostics/cup_v3_eval.jsonl')][1:]
print('attempts',len(R))
for ep in (0,15,27,49):
    idx=np.where(EI==ep)[0]; n=len(idx)
    r=R[ep]; print(f'ep{ep} frames {n} diag steps {r["steps"]} sum phases {sum(r["phase_steps"])}')
    for ph in r['phases'][1:]:
        s=ph['step']; best=None
        for off in range(-8,4):
            k=s+off
            if 0<=k<n:
                e=np.linalg.norm(hand_world(S[idx[k]])-np.array(ph['hand']))
                if best is None or e<best[0]: best=(e,off)
        print(f'   phase {ph["phase"]} step {s}: best frame offset {best[1]} err {1000*best[0]:.1f} mm')
