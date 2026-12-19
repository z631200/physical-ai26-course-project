"""P1.5 figures from offline-checks/p15_descent.py output and the same raw files.

Fig. A  p15_descent_examples.png: four rollouts aligned on step number (011234 ep3 drift during descent, 044936 ep0
        drift before descent, 056170 ep1 realigned then failed, 056170 ep4 realigned and succeeded). Top: blue-pink
        dx, dy (mm) with the 20 mm tolerance; bottom: blue-pink dz (mm) with the 80-100 mm band and the hand height.
        Vertical marks: A first aligned, X first misaligned, B realigned, D descent onset (5 mm), Z band entry,
        R open command; grey ticks: action-chunk boundaries (h100: 101, 201, ...).
Fig. B  p15_along_after_align.png: along-track error (blue past pink, mm) versus steps since first alignment A,
        50 V5 demonstrations (grey) and the 14 rollouts that aligned (coloured by outcome), up to the open command
        or the last visible step.
Run from the workspace root (after p15_descent.py):
    physical-ai26-course-project/.venv/bin/python experiment_records/plot_p15_descent.py
"""
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(root / "offline-checks"))
import p15_descent as P  # noqa: E402

S = json.loads((root / "experiment_records/p15_summary.json").read_text())
rows = {(r["ckpt"], r["ep"]): r for r in S["rows"]}
eps = {(e["ckpt"], e["ep"]): e for e in P.rollout_tracks(S["batch"])}
ink, sub, grid = "#17324a", "#486377", "#dae3e8"
C = dict(dx="#b5523b", dy="#2f6f9f", dz="#007d75", hand="#8c6bb1")
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                     "font.size": 9, "svg.fonttype": "none"})
out = root / "experiment_records/figures"

EX = [(("011234", 3), "Drift during descent"), (("044936", 0), "Drift before descent"),
      (("056170", 1), "Realigned before opening"), (("056170", 4), "Realigned during descent")]
fig, axes = plt.subplots(2, 4, figsize=(14, 6.6), sharex="col", gridspec_kw={"height_ratios": [1.1, 1]})
fig.subplots_adjust(left=.055, right=.99, top=.80, bottom=.1, wspace=.22, hspace=.12)
fig.text(.01, .955, "V5 ACT rollouts: alignment, descent and release events (E50, h100, seed 42)", size=15, weight="bold")
fig.text(.01, .91, "Blue minus pink cup root, mm. A first aligned (|dx|,|dy| ≤ 20), X first misaligned, B realigned, "
         "D hand descent onset (≥ 5 mm in 10 steps), Z entry into 80–100 mm, R gripper-open command.", size=9.5, color=sub)
for c, ((ck, ep), title) in enumerate(EX):
    e, r = eps[(ck, ep)], rows[(ck, ep)]
    tr = e["tr"]
    lo = max(tr.first, r["A"] - 24)
    hi = min(tr.last, (r["R"] or tr.last) + 12)
    s = [x for x in range(lo, hi + 1) if tr.has(x)]
    d = [tr.at(tr.d, x) for x in s]
    hz = [1000 * (tr.at(tr.hand, x)[2] - tr.at(tr.pink, x)[2]) for x in s]
    a0, a1 = axes[0, c], axes[1, c]
    a0.axhspan(-20, 20, color="#007d75", alpha=.07)
    a0.plot(s, [v[0] for v in d], color=C["dx"], lw=1.6, label="dx (world X)")
    a0.plot(s, [v[1] for v in d], color=C["dy"], lw=1.6, label="dy (world Y)")
    a1.axhspan(80, 100, color="#007d75", alpha=.10)
    a1.plot(s, [v[2] for v in d], color=C["dz"], lw=1.6, label="dz (cups)")
    a1.plot(s, hz, color=C["hand"], lw=1.1, ls="--", label="hand above pink")
    a0.set_ylim(-55, 90)
    a1.set_ylim(0, 220)
    for ax in (a0, a1):
        ax.spines[:].set_visible(False)
        ax.grid(color=grid)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for b in range(101, hi + 1, 100):
            if lo <= b <= hi:
                ax.axvline(b, color="#9aa9b3", lw=.7, ls=(0, (1, 2)))
        marks = [(k, col, r.get(k)) for k, col in (("A", "#007d75"), ("X", "#b5523b"), ("B", "#2f6f9f"),
                 ("D", "#8c6bb1"), ("Z", "#17324a"), ("R", "#d99058")) if r.get(k) and lo <= r.get(k) <= hi]
        marks.sort(key=lambda m: m[2])
        for i, (k, col, v) in enumerate(marks):
            ax.axvline(v, color=col, lw=1.1)
            if ax is a0:
                ax.text(v + 1, -53 + 10 * (i % 3), k, color=col, ha="left", va="bottom", size=8.5, weight="bold", bbox=dict(fc="white", ec="none", pad=.4))
    a0.set_title(f"{ck} · episode {ep}\n{title} · {('success' if e['status'] == 'succeeded' else 'timeout')}",
                 loc="left", size=10, weight="bold", pad=8)
    a1.set_xlabel("Step (60 Hz)")
    a1.set_xlim(lo, hi)
    if c == 0:
        a0.set_ylabel("Horizontal offset (mm)")
        a1.set_ylabel("Height (mm)")
        a0.legend(frameon=False, fontsize=8, loc="upper left")
        a1.legend(frameon=False, fontsize=8, loc="lower left")
fig.text(.01, .02, "Shaded: ±20 mm tolerance (top) and 80–100 mm height band (bottom). Dotted grey: action-chunk boundaries "
         "(new inference every 100 steps). The terminal frame is unavailable.", size=8.5, color=sub)
fig.savefig(out / "p15_descent_examples.png", dpi=180)
plt.close(fig)

# ---------------- Fig. B ------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9.5, 4.8))
fig.subplots_adjust(left=.08, right=.98, top=.80, bottom=.12)
fig.text(.01, .95, "Along-track error after the first horizontal alignment", size=14, weight="bold")
fig.text(.01, .845, "Blue past pink along the carry direction (mm). Grey: 50 V5 demonstrations, A to the last step before opening.\n"
         "Colour: the 14 E50 rollouts that aligned, A through the last visible step before opening or termination.", size=9.5, color=sub)
for dm in P.demo_tracks():
    tr = dm["tr"]
    ev = P.events(tr, dm["lift"], dm["R"])
    if not ev.get("A"):
        continue
    al = P.along_lat(tr, dm["lift"])
    end = (dm["R"] - 1) if dm["R"] else tr.last
    xs = [x for x in range(ev["A"], end + 1) if tr.has(x)]
    ax.plot([x - ev["A"] for x in xs], [al(tr.at(tr.d, x))[0] for x in xs], color="#9aa9b3", lw=.7, alpha=.6)
seen = set()
for (ck, ep), r in rows.items():
    if not r["A"]:
        continue
    tr = eps[(ck, ep)]["tr"]
    al = P.along_lat(tr, r["lift"])
    end = (r["R"] - 1) if r["R"] else tr.last
    xs = [x for x in range(r["A"], end + 1) if tr.has(x)]
    col = "#007d75" if r["status"] == "succeeded" else "#b5523b"
    lab = "rollout, success" if col == "#007d75" else "rollout, failed"
    ax.plot([x - r["A"] for x in xs], [al(tr.at(tr.d, x))[0] for x in xs], color=col, lw=1.3,
            label=lab if lab not in seen else None)
    seen.add(lab)
ax.plot([], [], color="#9aa9b3", lw=1, label="V5 demonstration")
ax.axhline(0, color=ink, lw=.8)
ax.spines[:].set_visible(False)
ax.grid(color=grid)
ax.tick_params(length=0)
ax.set_xlabel("Steps since first alignment A")
ax.set_ylabel("Along-track error (mm)")
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.savefig(out / "p15_along_after_align.png", dpi=180)
print(out / "p15_descent_examples.png", out / "p15_along_after_align.png")
