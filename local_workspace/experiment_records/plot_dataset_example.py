"""P0-7 (companion to the rerun screenshot): one recorded episode as the policy sees it.

Front and wrist frames at five key frames plus the 9-D state and 8-D action of the whole episode, read through
LeRobotDataset from datasets/local/<repo>. Key frames are located from the recorded action itself:
first frame, gripper-close command, midpoint between close and open (carrying), gripper-open command and
the last frame. Frame numbers are dataset frame_index values (60 fps).
Run from the workspace root:
    physical-ai26-course-project/.venv/bin/python experiment_records/plot_dataset_example.py [repo] [episode]
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parent.parent
repo_dir = root / "physical-ai26-course-project"
REPO = sys.argv[1] if len(sys.argv) > 1 else "cup_v5_eval"
EP = int(sys.argv[2]) if len(sys.argv) > 2 else 0

from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

ds = LeRobotDataset(f"local/{REPO}", root=repo_dir / "datasets/local" / REPO, episodes=[EP])
n = len(ds)
cols = ["action", "observation.state", "frame_index", "episode_index"]
tab = ds.hf_dataset.select_columns(cols).with_format("numpy")
act = np.stack(tab["action"])
state = np.stack(tab["observation.state"])
fidx = np.asarray(tab["frame_index"]).ravel()
assert (np.asarray(tab["episode_index"]).ravel() == EP).all() and (fidx == np.arange(n)).all()

g = act[:, 7]                        # gripper command (dim_7)
lo, hi = g.min(), g.max()
mid = (lo + hi) / 2
closing = np.where((g[:-1] > mid) & (g[1:] <= mid))[0]
opening = np.where((g[:-1] <= mid) & (g[1:] > mid))[0]
assert len(closing) == 1 and len(opening) == 1, (closing, opening)
close_f, open_f = int(closing[0] + 1), int(opening[0] + 1)
carry_f = int((close_f + open_f) // 2)
keys = [("Start", 0), ("Gripper close cmd", close_f), ("Carrying (midpoint)", carry_f),
        ("Gripper open cmd", open_f), ("Last frame", n - 1)]


def img(i, k):
    x = ds[i][k]
    x = x.numpy() if hasattr(x, "numpy") else np.asarray(x)
    return np.clip(np.transpose(x, (1, 2, 0)), 0, 1) if x.shape[0] == 3 else x


ink, sub, grid = "#17324a", "#486377", "#dae3e8"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                     "font.size": 9.5, "svg.fonttype": "none"})
fig = plt.figure(figsize=(13, 9.4))
gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 1.05, 1.05], hspace=.42, wspace=.06,
                      left=.065, right=.985, top=.83, bottom=.06)
fig.text(.02, .955, f"Recorded demonstration: {REPO}, episode {EP}", size=17, weight="bold")
fig.text(.02, .918, f"LeRobot v3 · {n} frames at {ds.fps} fps · front and wrist RGB 480×640 · "
         "9-D joint state, 8-D joint action (7 arm joints + gripper)", size=10.5, color=sub)
for c, (lab, f) in enumerate(keys):
    for r, cam in enumerate(("observation.images.front", "observation.images.wrist")):
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(img(f, cam))
        ax.set_xticks([]), ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title(f"{lab}\nframe {f} · t = {f / ds.fps:.2f} s", size=9.5, loc="left")
        if c == 0:
            ax.set_ylabel(["front", "wrist"][r], size=10.5, weight="bold")
t = np.arange(n) / ds.fps
palette = ["#17324a", "#2f6f9f", "#5aa0c8", "#007d75", "#59b39f", "#b5523b", "#d99058", "#8c6bb1", "#c27ba0"]
for r, (arr, title, names) in enumerate([
        (state, "observation.state (rad / m)", [f"joint{i + 1}" for i in range(7)] + ["finger1", "finger2"]),
        (act, "action (rad; gripper command in dim 7)", [f"joint{i + 1}" for i in range(7)] + ["gripper"])]):
    ax = fig.add_subplot(gs[2 + r, :])
    for k in range(arr.shape[1]):
        ax.plot(t, arr[:, k], lw=1.3, color=palette[k], label=names[k])
    for lab, f in keys[1:-1]:
        ax.axvline(f / ds.fps, color=sub, lw=.8, ls=":")
    ax.set_title(title, loc="left", size=10.5, weight="bold", pad=6)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=grid)
    ax.tick_params(length=0)
    ax.set_xlim(0, t[-1])
    ax.legend(ncol=8, frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1, 1.0),
              handlelength=1.5, columnspacing=1.2) if r == 1 else None
    if r == 1:
        ax.set_xlabel("Time (s)", labelpad=2)
fig.text(.02, .012, "Dotted lines: gripper close, carry midpoint, gripper open. State shows both finger joints; "
         "the action has one gripper channel. Read with LeRobotDataset; the same episode is shown in the rerun viewer.",
         size=8.6, color=sub)
out = root / "experiment_records/figures"
for ext in ("png",):
    fig.savefig(out / f"dataset_example_{REPO}_ep{EP}.png", dpi=170)
meta = dict(repo=REPO, episode=EP, frames=n, fps=ds.fps, key_frames={k: f for k, f in keys},
            gripper_cmd_range=[float(lo), float(hi)])
(out / f"dataset_example_{REPO}_ep{EP}.json").write_text(json.dumps(meta, indent=1))
print(meta)
