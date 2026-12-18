"""V7.10 vs V7.8-C2 (handoff 2.4.37 section 4): phase 1 approach, descent / grip, carry.

usage: python3 -I offline-checks/v710_compare.py diagnostics/v78_seed505.jsonl diagnostics/v710_seed505.jsonl
Phase 1 judged by the original monitor (moves.above_blue.overshoot). Along d = the phase 1 monitor direction.
Descent deviation is against the last phase 1 blue reading (same base for both files).
"""
import json
import math
import sys


def attempts(path):
    return [r for r in (json.loads(l) for l in open(path)) if r.get('type') == 'attempt']


def p1(r):
    m = r['moves']['above_blue']
    ov = m['overshoot']
    d = ov['dir']
    P = r['sm_post_log']
    P1 = [x for x in P if x[1] == 0]
    P2 = [x for x in P if x[1] == 1]
    P4 = [x for x in P if x[1] == 3]
    al = lambda x: 1000 * (x[5] * d[0] + x[6] * d[1])
    bl = lambda x: 1000 * (x[8] * d[0] + x[9] * d[1])
    g = (P1[-1][8], P1[-1][9])
    dev2 = [1000 * ((x[5] - g[0]) * d[0] + (x[6] - g[1]) * d[1]) for x in P2]
    k2 = max(range(len(dev2)), key=lambda j: dev2[j])
    xy = lambda x: 1000 * math.hypot(x[5] - x[8], x[6] - x[9])
    n = len(P1)
    v3 = [al(P1[k]) - al(P1[k - 1]) for k in range(n - 4, n - 1)]     # pre-command speeds of the last 3 phase 1 steps
    fo = ov['first_hand_over']
    vrel = None
    if fo and fo >= 3:
        vrel = ((al(P1[fo - 2]) - al(P1[fo - 3])), (bl(P1[fo - 2]) - bl(P1[fo - 3])))
    cmd = (r.get('segments') or {}).get('0', {})
    return dict(planned=m['planned_steps'], arrive=m.get('move_steps'), change=m.get('settle_step'), holds=m['holds'],
                peak_hand=ov['max_hand_m'] * 1000, peak_ref=ov['max_ref_m'] * 1000, first_over=fo, peak_step=ov['max_hand_step'],
                drift=ov.get('max_drift_mm'), v_last3=[round(v, 4) for v in v3], v_cross=vrel,
                drift1=al(P2[0]) - al(P1[-1]), dev2=(round(dev2[k2], 4), k2 + 1), xy2=xy(P2[-1]), xy4=xy(P4[-1]),
                grip_dz=r.get('grip_dz'), min_w=r.get('min_closed_width'), push=r.get('push_before_lift'),
                lift=r.get('lift_step'), lost=r.get('lost_step'), yaw=r.get('yaw_offset'), steps=r['steps'],
                seg0_over=cmd.get('over_max_mm'))


def carry(r):
    c = r['moves']['carry']
    d = c['overshoot']['dir']
    P = [x for x in r['sm_post_log'] if x[1] == 4]
    g = P[-1][2:4]
    x = [1000 * ((p[5] - g[0]) * d[0] + (p[6] - g[1]) * d[1]) for p in P]
    t = sorted(x[-10:])
    st = c.get('settle', {})
    e, s = r['end'], r['segments']
    fp = [p for p in r['sm_post_log'] if p[1] == 5][:1]
    return dict(peak=c['overshoot']['max_hand_mm'], cross=[j + 1 for j in range(1, len(x)) if x[j] > 0 and x[j - 1] <= 0],
                settle=(st.get('first_b'), st.get('first_c1'), st.get('first_c2'), st.get('settle_step')), capped=r.get('capped'),
                med=round((t[4] + t[5]) / 2, 4), rng=round(t[-1] - t[0], 4),
                drift1=None if not fp else round(1000 * ((fp[0][5] - P[-1][5]) * d[0] + (fp[0][6] - P[-1][6]) * d[1]), 4),
                cups=round(s['5'].get('cups_xy_at_place_start_mm'), 3),
                final=(round(1000 * (e['blue'][0] - e['pink'][0]), 1), round(1000 * (e['blue'][1] - e['pink'][1]), 1)),
                start=[round(v, 5) for v in P[0][5:8]], nfail=r['cmd_check']['n_fails'],
                over=(r.get('along') or {}).get('n_step_over'), inf=(r.get('along') or {}).get('infeasible'),
                reject=r.get('reject_reasons'), sm=r.get('sm_success'), ev=r.get('eval_success'))


def main():
    A, B = attempts(sys.argv[1]), attempts(sys.argv[2])
    for a, b in zip(A, B):
        print(f'attempt {a["attempt"]}: start same {a["start"] == b["start"]}; first sm_log difference at total step '
              f'{next((x[0] for x, y in zip(a["sm_log"], b["sm_log"]) if x != y), None)}')
        pa, pb = p1(a), p1(b)
        for k in pa:
            f = lambda v: f'{v:.4f}' if isinstance(v, float) else str(v)
            print(f'   p1 {k:10s} 45: {f(pa[k]):34s} 90: {f(pb[k])}')
        ca, cb = carry(a), carry(b)
        for k in ca:
            print(f'   p5 {k:10s} 45: {str(ca[k]):34s} 90: {cb[k]}')


main()
