"""P1 rollout screenshots (V5 checkpoint 044936, h100, seed 42): one success and two failure modes.

Source: outputs/v5_ckpt_dev/b1/044936/shots/*.jpg, Isaac Sim window captured with xwd every 4 s of wall-clock time
by run-p1-ckpt.sh (the simulation ran at roughly half real time, ~29 steps/s, so one capture ≈ 120 steps).
Episode boundaries were read from the lighting change between episodes; times are seconds since the first capture
of that episode, so they are approximate. Crops: front viewport (472,177)-(890,410) of the 1280-px capture.
Run from the workspace root:
    physical-ai26-course-project/.venv/bin/python experiment_records/plot_p1_rollout_frames.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

root = Path(__file__).resolve().parent.parent
shots = root / "physical-ai26-course-project/outputs/v5_ckpt_dev/b1/044936/shots"
FRONT = (472, 177, 890, 410)
ROWS = [  # (title, episode start capture, captures)
    ("Episode 1 · success (805 steps)", "152301",
     ["152301_014", "152309_016", "152317_018", "152325_020", "152329_021"]),
    ("Episode 0 · lifted and aligned, but kept ≥ 124 mm high (timeout)", "152220",
     ["152224_005", "152232_007", "152240_009", "152249_011", "152257_013"]),
    ("Episode 2 · gripper closed 14 mm off the cup, never lifted (timeout)", "152334",
     ["152338_023", "152346_025", "152354_027", "152402_029", "152414_032"]),
]


def secs(hms):
    return int(hms[:2]) * 3600 + int(hms[2:4]) * 60 + int(hms[4:6])


ink, sub = "#17324a", "#486377"
plt.rcParams.update({"text.color": ink, "font.size": 9.5})
fig, axes = plt.subplots(3, 5, figsize=(13, 7.0))
fig.subplots_adjust(left=.01, right=.99, top=.86, bottom=.06, wspace=.03, hspace=.32)
fig.text(.01, .955, "V5 ACT rollouts (checkpoint 044936, h100, seed 42): front camera", size=16, weight="bold")
fig.text(.01, .915, "Window captures every 4 s of wall-clock time (≈ 120 simulation steps); t = seconds since the "
         "episode's first capture, approximate.", size=10, color=sub)
for r, (title, start, names) in enumerate(ROWS):
    for c, n in enumerate(names):
        ax = axes[r, c]
        ax.imshow(Image.open(shots / f"{n}.jpg").crop(FRONT))
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(.02, .96, f"t ≈ {secs(n[:6]) - secs(start)} s", transform=ax.transAxes, va="top", size=8.5,
                color="white", bbox=dict(fc="#17324acc", ec="none", pad=1.5))
    axes[r, 0].set_title(title, loc="left", size=10.5, weight="bold", pad=5)
fig.text(.01, .015, "Episode numbers from 0, as in the official rollout log 20261219-152217.jsonl.", size=8.5, color=sub)
out = root / "experiment_records/figures/p1_rollout_frames_044936.png"
fig.savefig(out, dpi=170)
print(out)
