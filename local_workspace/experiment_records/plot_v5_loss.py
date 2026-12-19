"""Plot the existing V5 ACT log without loading the policy or simulator."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

root = Path(__file__).resolve().parent.parent
cfg = json.loads((root / "physical-ai26-course-project/outputs/train/cup_v5_eval/checkpoints/056170/pretrained_model/train_config.json").read_text())
log = (root / "cup_v5_eval-train.log").read_text()
points = re.findall(r"epch:([\d.]+) loss:([\d.]+)", log)
assert len(points) == cfg["steps"] // cfg["log_freq"] == 112
assert "End of training" in log and "56170/56170" in log
x, y = zip(*[(float(e), float(v)) for e, v in points])
assert all(a < b for a, b in zip(x, x[1:]))
out = root / "experiment_records/figures"
out.mkdir(exist_ok=True)
ink, teal = "#17324a", "#007d75"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink, "font.size": 10, "svg.fonttype": "none"})
fig, axes = plt.subplots(1, 2, figsize=(11, 4.65), gridspec_kw={"width_ratios":[1.5,1]})
fig.subplots_adjust(left=.085, right=.974, bottom=.21, top=.75, wspace=.27)
fig.text(.035,.895,"V5 ACT training loss",size=18,weight="bold")
fig.text(.035,.83,"50 demonstrations   /   Batch size 4   /   112 observations at 500-update intervals",color="#486377",size=11)
for i, ax in enumerate(axes):
    ax.set_title(["Full training run · log scale","Final epoch · linear scale"][i],loc="left",fontsize=11,weight="bold",pad=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#dae3e8")
    ax.set_axisbelow(True)
    ax.tick_params(which="both",length=0,pad=6)
    ax.set_xlabel("Epoch",labelpad=5)
    if i==0:
        ax.set_ylabel("Training loss")
        ax.set_yscale("log")
        ax.set(xlim=(-.05,5.05),ylim=(.032,8))
        ax.yaxis.set_major_locator(FixedLocator([.04,.1,.2,.5,1,2,5]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v:g}"))
        ax.plot(x,y,color=teal,lw=2)
        ax.annotate("5.511",(x[0],y[0]),xytext=(10,-3),textcoords="offset points",weight="bold")
    else:
        ax.set(xlim=(3.99,5.01),ylim=(.040,.052))
        ax.yaxis.set_major_locator(MultipleLocator(.002))
        ax.plot(x,y,color=teal,lw=1.8,marker="o",ms=4)
        ax.annotate("0.043",(x[-1],y[-1]),xytext=(-7,-16),ha="right",textcoords="offset points",weight="bold")
    ax.scatter(x[-1],y[-1],s=38,color=ink,zorder=3)
fig.text(.035,.038,"Last logged loss at update 56,000. Training ended at 56,170 updates. No validation loss was logged.",size=9,color="#486377")
for ext in ("png","svg"):
    fig.savefig(out / f"cup_v5_eval_loss.{ext}",dpi=200)
print(len(points), min(y[-22:]),max(y[-22:]))
