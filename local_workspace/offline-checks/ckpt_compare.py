"""Offline checkpoint comparison on unseen cup_v3_wide demos (no simulator).

Same method as step3w.py: at fixed demo frames, predict one 100-step chunk and compare
the hand position (FK of joint targets) with the demo's. Adds two grasp points.
Frames are decoded once and reused for every checkpoint.

Run from the repo dir with the ACT env:
  .venv/bin/python -I ../offline-checks/ckpt_compare.py [--ckpts 011726,023452,...] [--tag name]
"""
import argparse, json, sys, time
import numpy as np, torch
sys.path.insert(0, '/home/cheng/桌面/phyai_team/offline-checks')
from fk import hand_world
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

ap = argparse.ArgumentParser()
ap.add_argument('--train_dir', default='outputs/train/cup_v3_eval')
ap.add_argument('--ckpts', default='011726,023452,035178,046904,058630')
ap.add_argument('--dataset', default='cup_v3_wide')
ap.add_argument('--diag', default='/home/cheng/桌面/phyai_team/diagnostics/cup_v3_wide.jsonl')
ap.add_argument('--out_dir', default='/home/cheng/桌面/phyai_team/diagnostics')
ap.add_argument('--tag', default='wide')
a = ap.parse_args()

ds = LeRobotDataset(f'local/{a.dataset}', root=f'datasets/local/{a.dataset}')
hf = ds.hf_dataset.with_format('numpy'); A = np.stack(hf['action'])
R = [x for x in (json.loads(l) for l in open(a.diag)) if x.get('type') == 'attempt']
inside = lambda b, p: 8.80 <= b[0] <= 9.00 and 6.38 <= b[1] <= 6.58 and 9.00 <= p[0] <= 9.20 and 6.38 <= p[1] <= 6.58
sel = [e for e in range(len(R)) if inside(R[e]['start']['blue'], R[e]['start']['pink'])]
print('episodes', ds.meta.total_episodes, 'attempts', len(R), 'in eval area', len(sel), flush=True)

# Points: touch start, 30 steps before the gripper closes, carry start, carry middle, align start, place start.
PTS = ['touch0', 'pre_grasp', 'carry0', 'carry_mid', 'align0', 'place0']
cache = []  # (ep, point, frame k, obs dict on cpu, true hand path, true gripper)
t0 = time.time()
for ep in sel:
    r = R[ep]; fr = ds.meta.episodes[ep]['dataset_from_index']; n = ds.meta.episodes[ep]['length']
    st = {p['phase']: p['step'] - 5 for p in r['phases']}
    for name, k in zip(PTS, [st[2], st[3] - 30, st[5], (st[5] + st[6]) // 2, st[6], st[7]]):
        it = ds[fr + k]
        obs = {kk: (v.unsqueeze(0).half() if v.dtype == torch.float32 and v.ndim == 3 else v.unsqueeze(0))
               for kk, v in it.items() if kk.startswith('observation.')}
        m = min(100, n - k)
        T = np.array([hand_world(A[fr + k + j]) for j in range(m)])
        cache.append((ep, name, k, obs, it['task'], T, A[fr + k:fr + k + m, 7].copy()))
print(f'decoded {len(cache)} frames in {time.time() - t0:.0f}s', flush=True)


def first_close(g):
    i = np.where(g < 0)[0]
    return int(i[0]) if len(i) else None


summary = {}
for ck_name in a.ckpts.split(','):
    ck = f'{a.train_dir}/checkpoints/{ck_name}/pretrained_model'
    pol = get_policy_class('act').from_pretrained(ck, local_files_only=True).to('cuda').eval()
    pre, post = make_pre_post_processors(pol.config, pretrained_path=ck,
                                         preprocessor_overrides={'device_processor': {'device': 'cuda'},
                                                                 'rename_observations_processor': {'rename_map': {}}},
                                         postprocessor_overrides={'device_processor': {'device': 'cuda'}})
    res = {p: [] for p in PTS}
    t0 = time.time()
    for ep, name, k, obs, task, T, G in cache:
        o = {kk: (v.float() if v.dtype == torch.float16 else v) for kk, v in obs.items()}
        o['task'] = [task]
        with torch.inference_mode():
            ch = post(pol.predict_action_chunk(pre(o)))[0].cpu().numpy()
        m = len(T)
        P = np.array([hand_world(ch[j]) for j in range(m)])
        d = P[-1, :2] - T[-1, :2]
        res[name].append(dict(ep=ep, frame=k, e0=float(np.linalg.norm(P[0, :2] - T[0, :2])),
                              eend=float(np.linalg.norm(d)), dx=float(d[0]), dy=float(d[1]),
                              ez=float(abs(P[-1, 2] - T[-1, 2])),
                              close_pred=first_close(ch[:m, 7]), close_true=first_close(G)))
    s = {}
    for name in PTS:
        L = res[name]; mm = lambda key: np.array([x[key] for x in L]) * 1000
        row = dict(n=len(L), eend_med=float(np.median(mm('eend'))), eend_p90=float(np.percentile(mm('eend'), 90)),
                   eend_max=float(mm('eend').max()), dx_mean=float(mm('dx').mean()), dy_mean=float(mm('dy').mean()),
                   plus_x=int((mm('dx') > 0).sum()), ez_med=float(np.median(mm('ez'))), e0_med=float(np.median(mm('e0'))))
        if name == 'pre_grasp':
            dc = [abs(x['close_pred'] - x['close_true']) for x in L if x['close_pred'] is not None and x['close_true'] is not None]
            row.update(close_missing=sum(x['close_pred'] is None for x in L),
                       close_diff_med=float(np.median(dc)) if dc else None,
                       close_diff_max=int(max(dc)) if dc else None)
        s[name] = row
    summary[ck_name] = s
    json.dump(res, open(f'{a.out_dir}/offline-ckpt-{a.tag}-{ck_name}.json', 'w'))
    print(f'== {ck_name} ({time.time() - t0:.0f}s)', flush=True)
    for name in PTS:
        r_ = s[name]
        extra = (f" | close missing {r_['close_missing']} diff med {r_['close_diff_med']} max {r_['close_diff_max']}"
                 if name == 'pre_grasp' else '')
        print(f"  {name:9s} end err med {r_['eend_med']:5.1f} p90 {r_['eend_p90']:5.1f} max {r_['eend_max']:5.1f} | "
              f"X bias {r_['dx_mean']:+5.1f} (+X {r_['plus_x']}/{r_['n']}) Y bias {r_['dy_mean']:+5.1f} | "
              f"z med {r_['ez_med']:4.1f} | first {r_['e0_med']:4.1f} mm{extra}", flush=True)
    del pol
    torch.cuda.empty_cache()
json.dump(summary, open(f'{a.out_dir}/offline-ckpt-{a.tag}-summary.json', 'w'), indent=1)
print('summary written', flush=True)
