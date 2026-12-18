"""Per-episode summary of rollout-diag JSONL files (grasp, carry alignment, release).
usage: python rollout_cmp.py diagnostics/<a>.jsonl [more.jsonl ...]"""
import json, math, sys
import numpy as np


def load(p):
    return [r for r in (json.loads(l) for l in open(p) if l.strip()) if r.get('type') == 'attempt']


def rows(r):
    out = []
    for t in r['trace_full']:
        flat = []
        for v in t:
            flat.extend(v if isinstance(v, list) else [v])
        out.append(flat)
    return np.array(out, dtype=float)


for path in sys.argv[1:]:
    print('##', path)
    for r in load(path):
        T = rows(r)
        st, H, B, P = T[:, 0], T[:, 1:4], T[:, 4:7], T[:, 7:10]
        cl = [e for e in r['events'] if e.get('event') == 'close']
        s = f" ep{r['attempt']} {r['label']:20s} steps {r['steps']:4d}"
        if cl:
            c = cl[0]
            s += f" close@{c['step']} xy {1000 * math.dist(c['hand'][:2], c['blue'][:2]):.1f} dz {1000 * (c['hand'][2] - c['blue'][2]):.1f}"
        else:
            d = np.linalg.norm(H[:, :2] - B[:, :2], axis=1)
            k = int(np.argmin(d))
            s += f" no close; min hand-blue xy {1000 * d[k]:.1f} @{int(st[k])} z {1000 * (H[k, 2] - B[k, 2]):.0f}; blue pushed {1000 * np.linalg.norm(B[-1, :2] - B[0, :2]):.0f} mm"
        if r['lift_step']:
            lifted = np.where(B[:, 2] - B[0, 2] > 0.03)[0]
            rel = B[lifted, :2] - P[lifted, :2]
            dz = B[lifted, 2] - P[lifted, 2]
            near = np.where((np.abs(rel) <= 0.02).all(1))[0]
            s += f" | lift@{r['lift_step']}"
            if len(near):
                s += f" first xy<=2cm @{int(st[lifted[near[0]]])} dz {1000 * dz[near[0]]:.0f}, min dz there {1000 * dz[near].min():.0f}"
            else:
                k = int(np.argmin(np.linalg.norm(rel, axis=1)))
                s += f" never within 2cm (closest {1000 * np.linalg.norm(rel[k]):.0f} mm, dz {1000 * dz[k]:.0f})"
            s += f"; dx past pink max {1000 * rel[:, 0].max():.0f}"
        if r['release_step']:
            k = int(np.searchsorted(st, r['release_step']))
            s += f" | release@{r['release_step']} off {[round(1000 * v) for v in B[k] - P[k]]}"
        print(s)
