"""P0-6: V5 vs V7.8-C2 carry (phase 4 in both logs) on the same three starts (seed 505, attempts 1-3).

Data (existing diagnostics only, no simulator):
  diagnostics/cup_v5_eval.jsonl   formal V5 recording, attempts 1-3 = episodes 0-2 of cup_v5_eval
  diagnostics/v78_seed505.jsonl   V7.8-C2 scratch trial (not saved: strict zero-overshoot rule)
sm_log rows: total, phase, ref xyz, hand xyz (read before the command), blue xyz, pink xyz[, width].

Projection: one horizontal direction per start, d = unit(V5 carry ref start -> V5 carry goal); the angle to the
V7.8 run's own direction is printed. e = (p_xy - goal_xy) . d per run (own goal = last carry ref),
negative before the goal, positive past it. Monitor window = carry rows + the first place row, the window of
the strict save rule. Max overshoot is reported both with the common d and with the run's own d
(cup_v7_profile.OvershootMonitor, the value used by the save rule).
Run from the workspace root:
    physical-ai26-course-project/.venv/bin/python experiment_records/plot_v5_v78_carry.py
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root))
import cup_v7_profile as prof  # noqa: E402

HZ, CARRY, PLACE = 60, 4, 5
RUNS = [("V5", root / "diagnostics/cup_v5_eval.jsonl", "#b5523b"),
        ("V7.8-C2", root / "diagnostics/v78_seed505.jsonl", "#007d75")]


def attempts(path, n=3):
    rs = [r for r in (json.loads(l) for l in open(path)) if r.get("type") == "attempt"]
    return rs[:n]


def window(r):
    log = r["sm_log"]
    idx = [i for i, x in enumerate(log) if x[1] == CARRY]
    assert idx == list(range(idx[0], idx[-1] + 1)) and log[idx[-1] + 1][1] == PLACE
    return log, idx, idx + [idx[-1] + 1]


def unit(a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy)
    return dx / n, dy / n


data = {lab: attempts(p) for lab, p, _ in RUNS}
for i in range(3):
    assert data["V5"][i]["start"] == data["V7.8-C2"][i]["start"], f"start {i + 1} differs"

rows, summary = [], []
for i in range(3):
    log5, idx5, _ = window(data["V5"][i])
    d = unit(log5[idx5[0]][2:5], log5[idx5[-1]][2:5])
    per = {}
    for lab, _, _ in RUNS:
        r = data[lab][i]
        log, idx, mon_rows = window(r)
        start, goal = log[idx[0]][2:5], log[idx[-1]][2:5]
        own = unit(start, goal)
        ang = math.degrees(math.acos(max(-1, min(1, own[0] * d[0] + own[1] * d[1]))))
        e = lambda p: 1000 * ((p[0] - goal[0]) * d[0] + (p[1] - goal[1]) * d[1])
        t = [(log[k][0] - log[idx[0]][0]) / HZ for k in mon_rows]
        ref = [e(log[k][2:5]) for k in mon_rows]
        hand = [e(log[k][5:8]) for k in mon_rows]
        lat = [1000 * (-(log[k][5] - goal[0]) * d[1] + (log[k][6] - goal[1]) * d[0]) for k in mon_rows]
        cups = [1000 * math.hypot(log[k][8] - log[k][11], log[k][9] - log[k][12]) for k in mon_rows]
        hs = [0.0] + [1000 * ((log[b][5] - log[a][5]) * d[0] + (log[b][6] - log[a][6]) * d[1])
                      for a, b in zip(mon_rows, mon_rows[1:])]
        mon = prof.OvershootMonitor(start, goal)
        for k in mon_rows:
            mon.update(log[k][2:5], log[k][5:8])
        s = mon.summary()
        stored = ((r.get("moves") or {}).get("carry") or {}).get("overshoot", {}) or {}
        per[lab] = dict(t=t, ref=ref, hand=hand, lat=lat, cups=cups, hs=hs, ang=ang,
                        steps=len(idx), length=1000 * math.hypot(goal[0] - start[0], goal[1] - start[1]),
                        over_common=max(hand), over_own=s["max_hand_mm"], over_ref=max(ref),
                        stored=stored.get("max_hand_mm"), peak_speed=max(hs),
                        end_speed=abs(hs[-1]), cups_end=cups[-1], lat_end=lat[-1],
                        first_over=next((tt for tt, h in zip(t, hand) if h > 0), None))
        summary.append(dict(start=i + 1, run=lab, **{k: v for k, v in per[lab].items()
                                                      if k not in ("t", "ref", "hand", "lat", "cups", "hs")}))
    rows.append(per)

# ---------------- figure -------------------------------------------------------------
ink, sub, grid = "#17324a", "#486377", "#dae3e8"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                     "font.size": 9.5, "svg.fonttype": "none"})
fig, axes = plt.subplots(3, 3, figsize=(13, 9.6))
fig.subplots_adjust(left=.07, right=.985, top=.855, bottom=.075, wspace=.24, hspace=.48)
fig.text(.02, .955, "Carry phase: V5 vs V7.8-C2 (S-curve with along-track feedback)", size=17, weight="bold")
fig.text(.02, .915, "Same three starts (seed 505, attempts 1–3), one run per controller and start. "
         "Along-track axis fixed per start (V5 carry direction); window = carry + first place step.",
         size=10.5, color=sub)
cols = ["Hand speed along the carry (mm/step, 60 Hz)", "Hand past the goal, last 2.8 s (mm)",
        "Blue-to-pink cup XY distance (mm)"]
for i, per in enumerate(rows):
    for j in range(3):
        ax = axes[i, j]
        ax.spines[:].set_visible(False)
        ax.grid(color=grid)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=4)
        if i == 0:
            ax.set_title(cols[j], loc="left", size=10.5, weight="bold", pad=10)
        if i == 2:
            ax.set_xlabel("Time since carry start (s)")
        for lab, _, c in RUNS:
            p = per[lab]
            if j == 0:
                ax.plot(p["t"], p["hs"], color=c, lw=1.6, label=lab)
            elif j == 1:
                ax.plot(p["t"], p["ref"], color=c, lw=1, ls="--", alpha=.8)
                ax.plot(p["t"], p["hand"], color=c, lw=1.8, label=f"{lab} hand (max {p['over_common']:+.2f})")
            else:
                ax.plot(p["t"], p["cups"], color=c, lw=1.6, label=lab)
        if j == 1:
            ax.set_ylim(-25, 14)
            ax.axhline(0, color=ink, lw=.9)
            ax.axhspan(0, 14, color="#b5523b", alpha=.06)
            ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=.92, fontsize=8.3, loc="lower right")
            tend = max(max(per[l]["t"]) for l, _, _ in RUNS)
            ax.set_xlim(tend - 2.8, tend + .05)
        if j == 2:
            ax.axhline(20, color=sub, lw=.9, ls=":")
            ax.text(.01, 20, " 20 mm success limit (per axis)", va="bottom", size=7.8, color=sub,
                    transform=ax.get_yaxis_transform())
        if j == 0:
            ax.set_ylabel(f"Start {i + 1}", size=11, weight="bold")
            if i == 0:
                ax.legend(frameon=False, fontsize=8.5)
fig.text(.02, .018, "Dashed lines in the middle column: reference. Numbers in the legend: maximum hand overshoot "
         "past the goal in the window (mm). Scratch V7.8-C2 runs were rejected by the strict rule (phase-1 overshoot).",
         size=8.6, color=sub)
out = root / "experiment_records/figures"
for ext in ("png", "svg"):
    fig.savefig(out / f"carry_v5_vs_v78.{ext}", dpi=200)
plt.close(fig)
(out / "carry_v5_vs_v78.json").write_text(json.dumps(summary, indent=1))
for s in summary:
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
