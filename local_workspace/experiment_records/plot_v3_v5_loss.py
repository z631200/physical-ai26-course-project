"""P0-3/P0-4: plot V3 ACT loss and a V3/V5 overlay from the existing training logs.

Reads only the train logs and saved train_config.json files; no policy, simulator or GPU.
Run from the workspace root:
    physical-ai26-course-project/.venv/bin/python experiment_records/plot_v3_v5_loss.py
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

root = Path(__file__).resolve().parent.parent
train = root / "physical-ai26-course-project/outputs/train"
RUNS = {  # run -> (label, final checkpoint, colour)
    "cup_v3_eval": ("V3", "058630", "#b5523b"),
    "cup_v5_eval": ("V5", "056170", "#007d75"),
}


def load(run, ckpt):
    cfg = json.loads((train / run / "checkpoints" / ckpt / "pretrained_model/train_config.json").read_text())
    log = (root / f"{run}-train.log").read_text()
    pts = re.findall(r"epch:([\d.]+) loss:([\d.]+)", log)
    assert len(pts) == cfg["steps"] // cfg["log_freq"], (run, len(pts))
    assert "End of training" in log and f"{cfg['steps']}/{cfg['steps']}" in log
    x, y = zip(*[(float(e), float(v)) for e, v in pts])
    assert all(a < b for a, b in zip(x, x[1:]))
    upd = [cfg["log_freq"] * (i + 1) for i in range(len(pts))]
    saves = list(range(cfg["save_freq"], cfg["steps"] + 1, cfg["save_freq"]))
    return dict(cfg=cfg, x=x, y=y, upd=upd, saves=saves)


data = {r: load(r, c) for r, (_, c, _) in RUNS.items()}
out = root / "experiment_records/figures"
out.mkdir(exist_ok=True)
ink, sub, grid = "#17324a", "#486377", "#dae3e8"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink,
                     "font.size": 10, "svg.fonttype": "none"})


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, weight="bold", pad=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color=grid)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=0, pad=6)
    ax.set_xlabel("Epoch", labelpad=5)


def logy(ax):
    ax.set_yscale("log")
    ax.set(xlim=(-.05, 5.05), ylim=(.032, 8))
    ax.yaxis.set_major_locator(FixedLocator([.04, .1, .2, .5, 1, 2, 5]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_ylabel("Training loss")


# --- P0-3: V3 alone, same layout as the V5 figure -------------------------------
d = data["cup_v3_eval"]
col = RUNS["cup_v3_eval"][2]
fig, axes = plt.subplots(1, 2, figsize=(11, 4.65), gridspec_kw={"width_ratios": [1.5, 1]})
fig.subplots_adjust(left=.085, right=.974, bottom=.21, top=.75, wspace=.27)
fig.text(.035, .895, "V3 ACT training loss", size=18, weight="bold")
fig.text(.035, .83, f"50 demonstrations   /   Batch size 4   /   {len(d['x'])} observations at 500-update intervals",
         color=sub, size=11)
for i, ax in enumerate(axes):
    style(ax, ["Full training run · log scale", "Final epoch · linear scale"][i])
    if i == 0:
        logy(ax)
        ax.plot(d["x"], d["y"], color=col, lw=2)
        ax.annotate(f"{d['y'][0]:.3f}", (d["x"][0], d["y"][0]), xytext=(10, -3), textcoords="offset points", weight="bold")
    else:
        ax.set(xlim=(3.99, 5.01), ylim=(.040, .054))
        ax.yaxis.set_major_locator(MultipleLocator(.002))
        ax.plot(d["x"], d["y"], color=col, lw=1.8, marker="o", ms=4)
        ax.annotate(f"{d['y'][-1]:.3f}", (d["x"][-1], d["y"][-1]), xytext=(-7, 9), ha="right",
                    textcoords="offset points", weight="bold")
    ax.scatter(d["x"][-1], d["y"][-1], s=38, color=ink, zorder=3)
fig.text(.035, .038, f"Last logged loss at update {d['upd'][-1]:,}. Training ended at {d['cfg']['steps']:,} updates. "
         "No validation loss was logged.", size=9, color=sub)
for ext in ("png", "svg"):
    fig.savefig(out / f"cup_v3_eval_loss.{ext}", dpi=200)
plt.close(fig)

# --- P0-4: V3 / V5 overlay ------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4.65), gridspec_kw={"width_ratios": [1.5, 1]})
fig.subplots_adjust(left=.085, right=.974, bottom=.21, top=.75, wspace=.27)
fig.text(.035, .895, "V3 vs V5 ACT training loss", size=18, weight="bold")
fig.text(.035, .83, "Same ACT settings (seed 123, batch 4, lr 1e-5, chunk 100); x-axis in epochs because update counts differ",
         color=sub, size=11)
for i, ax in enumerate(axes):
    style(ax, ["Full training run · log scale", "Final epoch · linear scale"][i])
    if i == 0:
        logy(ax)
    else:
        ax.set(xlim=(3.99, 5.01), ylim=(.040, .054))
        ax.yaxis.set_major_locator(MultipleLocator(.002))
    for run, (lab, _, c) in RUNS.items():
        d = data[run]
        kw = dict(color=c, lw=2) if i == 0 else dict(color=c, lw=1.8, marker="o", ms=3.5)
        ax.plot(d["x"], d["y"], label=f"{lab}  ({d['cfg']['steps']:,} updates)", **kw)
        if i == 1:
            ax.annotate(f"{lab} {d['y'][-1]:.3f}", (d["x"][-1], d["y"][-1]), xytext=(-7, 16 if lab == "V3" else -16),
                        ha="right", textcoords="offset points", weight="bold", color=c)
    if i == 0:
        ax.legend(frameon=False, loc="upper right")
fig.text(.035, .038, "Loss logged every 500 updates. Checkpoints saved every epoch (V3: 11,726 updates; V5: 11,234). "
         "Last logged point precedes the final checkpoint. No validation loss.", size=9, color=sub)
for ext in ("png", "svg"):
    fig.savefig(out / f"cup_v3_v5_loss_overlay.{ext}", dpi=200)
plt.close(fig)

for run, (lab, _, _) in RUNS.items():
    d = data[run]
    tail = d["y"][-22:]
    print(f"{lab}: n={len(d['y'])} first={d['y'][0]} last={d['y'][-1]} @upd {d['upd'][-1]} (epoch {d['x'][-1]}), "
          f"steps={d['cfg']['steps']} saves={d['saves']} last22=[{min(tail)}, {max(tail)}]")
    for e in (1, 2, 3, 4):
        j = min(range(len(d['x'])), key=lambda k: abs(d['x'][k] - e))
        print(f"   ~epoch {d['x'][j]}: {d['y'][j]}")
