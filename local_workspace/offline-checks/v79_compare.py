"""V7.9 vs V7.8-C2 (handoff 2.4.32 section 4): first hold window, fixed window (V7.8 entry -5 .. +19), whole carry.

usage: python v79_compare.py diagnostics/v78_seed505.jsonl diagnostics/v79_seed505.jsonl [diagnostics/v77b_seed505.jsonl]
x = hand along the carry relative to the original goal (mm, + = past it), from sm_post_log (post-step) and, for the
pre-command reading, the along_log / sm_log of the next step. Steps are 1-based within phase 5.
"""
import json
import sys


def attempts(path):
    return [r for r in (json.loads(l) for l in open(path)) if r.get('type') == 'attempt']


def along_x(r):
    d = r['moves']['carry']['overshoot']['dir']
    P = [x for x in r['sm_post_log'] if x[1] == 4]
    g = P[-1][2:4]
    return [1000 * ((x[5] - g[0]) * d[0] + (x[6] - g[1]) * d[1]) for x in P], d, g


def windows(r):
    AL = [x for x in r['along_log'] if x[1] == 4]
    w, k = [], 0
    while k < len(AL):
        if 'held' in AL[k][6]:
            j = k
            while j < len(AL) and 'held' in AL[j][6]:
                j += 1
            w.append((k + 1, j))          # 1-based first / last held step
            k = j
        else:
            k += 1
    return w, AL


def summary(r):
    x, d, g = along_x(r)
    w, AL = windows(r)
    # pre-command reading at step k = post-step x of step k-1
    pre = lambda k: x[k - 2] if k >= 2 else None
    out = dict(n=len(x), windows=w)
    if w:
        a0, a1 = w[0]
        hx = lambda k: AL[k - 1][7] if AL[k - 1][7] is not None else pre(k)   # pre-command x of a held step (along_log, 1e-6 mm)
        prs = [hx(k) for k in range(a0, a1 + 1) if hx(k) is not None]
        first_pos = next((k for k in range(a0, a1 + 1) if hx(k) is not None and hx(k) > 0), None)
        out.update(first_win=w[0], first_win_peak=max(prs), first_pos=first_pos,
                   first_pos_after=None if first_pos is None else first_pos - a0,
                   release_x=x[a1 - 1], release_v=x[a1 - 1] - x[a1 - 2],
                   a_entry=AL[a0 - 2][5] if a0 >= 2 else None,
                   first_retreat=next((k for k in range(a0, a1 + 1) if AL[k - 1][5] > AL[k - 2][5] + 1e-9), None),
                   a_release=AL[a1 - 1][5])
    out['crossings'] = [j + 1 for j in range(1, len(x)) if x[j] > 0 and x[j - 1] <= 0]
    k = max(range(len(x)), key=lambda j: x[j])
    out.update(peak=r['moves']['carry']['overshoot']['max_hand_mm'], peak_at=k + 1, low_after=min(x[k:]))
    t = sorted(x[-10:])
    out.update(med=(t[4] + t[5]) / 2, rng=t[-1] - t[0])
    st = r['moves']['carry'].get('settle', {})
    out.update(settle=(st.get('first_b'), st.get('first_c1'), st.get('first_c2'), st.get('settle_step')),
               capped=r.get('capped'), steps=r['steps'])
    fp = [p for p in r['sm_post_log'] if p[1] == 5][:1]
    P = [p for p in r['sm_post_log'] if p[1] == 4]
    out['drift1'] = 1000 * ((fp[0][5] - P[-1][5]) * d[0] + (fp[0][6] - P[-1][6]) * d[1]) if fp else None
    e, s = r['end'], r['segments']
    out.update(cups=s['5'].get('cups_xy_at_place_start_mm'), final=(1000 * (e['blue'][0] - e['pink'][0]), 1000 * (e['blue'][1] - e['pink'][1])),
               nfail=r['cmd_check']['n_fails'], over=(r.get('along') or {}).get('n_step_over'),
               inf=(r.get('along') or {}).get('infeasible'), reject=r.get('reject_reasons'),
               guard=r['moves']['carry'].get('guard'))
    A = [y[5] for y in AL]
    out.update(rev=(r.get('along') or {}).get('reversals'), a_tv=sum(abs(A[i] - A[i - 1]) for i in range(1, len(A))))
    out['x'] = x
    return out


def main():
    base, new = attempts(sys.argv[1]), attempts(sys.argv[2])
    ref = attempts(sys.argv[3]) if len(sys.argv) > 3 else None
    for i in range(min(len(base), len(new))):
        b, n = summary(base[i]), summary(new[i])
        fd = next((x[0] for x, y in zip(base[i]['sm_log'], new[i]['sm_log']) if x != y), None)
        print(f'attempt {i + 1}: first sm_log difference at total step {fd}')
        e0 = b['first_win'][0]
        lo, hi = e0 - 5, e0 + 19
        fw = lambda s: max(s['x'][lo - 1:hi])
        for key in ('windows', 'first_win', 'first_win_peak', 'first_pos', 'first_pos_after', 'a_entry', 'first_retreat',
                    'a_release', 'release_x', 'release_v', 'crossings', 'peak', 'peak_at', 'low_after', 'med', 'rng', 'settle',
                    'capped', 'steps', 'drift1', 'rev', 'a_tv', 'cups', 'final', 'nfail', 'over', 'inf', 'guard', 'reject'):
            f = lambda v: f'{v:.4f}' if isinstance(v, float) else str(v)
            print(f'   {key:15s} V7.8 {f(b.get(key)):42s} V7.9 {f(n.get(key))}')
        print(f'   fixed window {lo}-{hi} (post-step x) peak: V7.8 {fw(b):.4f}  V7.9 {fw(n):.4f}')
        G = [g for g in new[i].get('guard_log') or []]
        hs = [g for g in G if g[8]]
        if hs:
            g0 = hs[0]
            print(f'   V7.9 first hold: step {g0[1]} H {g0[3]} s {g0[4]:.4f} v {g0[5]:.4f} s-4v {g0[6]:.4f} s-6v {g0[7]:.4f} ({g0[10]})')
        if ref:
            rr = summary(ref[i])
            print(f'   V7.7-B: peak {rr["peak"]}, med {rr["med"]:.4f}, rng {rr["rng"]:.4f}, changeover {rr["n"]}')
        xs = n['x']
        print('   V7.9 trace', ' '.join(f'{k}:{xs[k - 1]:+.2f}' for k in range(max(1, e0 - 10), len(xs) + 1, 5)))


main()
