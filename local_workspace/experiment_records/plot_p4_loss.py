"""Rebuild report Fig. 5 from the three archived ACT logs and final configs."""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter

root = Path(__file__).resolve().parents[1]
out = root / 'experiment_records/figures'
runs = [('V3', 'cup_v3_eval', 58630, 46901, '#b24d30'),
        ('V5', 'cup_v5_eval', 56170, 44935, '#007a70'),
        ('V7.8-C2', 'cup_v78_c2_act', 56170, 47133, '#5548b6')]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
fig.subplots_adjust(left=.085, right=.975, bottom=.16, top=.74, wspace=.24)
data = {}
for label, name, steps, frames, color in runs:
    base = root/'glows-results/p3' if label == 'V7.8-C2' else root
    cfg = json.loads((base/f'physical-ai26-course-project/outputs/train/{name}/checkpoints/{steps:06d}/pretrained_model/train_config.json').read_text())
    log = (base/f'{name}-train.log').read_text()
    points = re.findall(r'epch:([\d.]+) loss:([\d.]+)', log)
    assert cfg['steps'] == steps and cfg['batch_size'] == 4 and cfg['log_freq'] == 500
    assert len(points) == steps//500 and 'End of training' in log
    updates = list(range(500, steps+1, 500))
    passes = [4*u/frames for u in updates]
    assert all(abs(float(p[0])-x)<.01 for p,x in zip(points,passes))
    loss = [float(p[1]) for p in points]
    data[label] = dict(frames=frames, steps=steps, updates=updates, passes=passes, loss=loss)
    axes[0].plot([u/1000 for u in updates], loss, color=color, label=label, lw=1.7)
    axes[1].plot(passes, loss, color=color, lw=1.5, marker='.', ms=4)
    print(label, len(points), updates[-1], loss[-1])
for ax in axes:
    ax.spines[:].set_visible(False)
    ax.grid(axis='y', color='#dce5ed')
    ax.tick_params(which='both', length=0)
axes[0].set(yscale='log', xlabel='Updates (thousands)', ylabel='Training loss', xlim=(0,60))
axes[0].yaxis.set_major_locator(FixedLocator([.04,.1,.2,.5,1,2,5]))
axes[0].yaxis.set_major_formatter(FormatStrFormatter('%g'))
axes[1].set(xlim=(3.5,5.01), ylim=(.04,.062), xlabel='Nominal passes over saved frames')
axes[0].set_title('Full run · log scale', loc='left', fontsize=11)
axes[1].set_title('Late training · linear scale', loc='left', fontsize=11)
fig.text(.04,.89,'ACT training loss',weight='bold',size=17,color='#17324a')
fig.legend(loc='upper right',bbox_to_anchor=(.99,.99),ncol=3,frameon=False)
fig.savefig(out/'p4_loss.png',dpi=175)
(out/'p4_loss.json').write_text(json.dumps(data,indent=2)+'\n')
