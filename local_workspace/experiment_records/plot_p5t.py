"""Show P5-T development and confirmation separately, each with its own denominator."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parent
DIR=ROOT/'p5/continuation'

def draw():
    fig,axes=plt.subplots(1,2,figsize=(10,3.65),gridspec_kw={'width_ratios':[1,1.05]})
    fig.subplots_adjust(left=.08,right=.975,top=.72,bottom=.22,wspace=.26)
    for ax,stage,title in zip(axes,['t-dev','t-formal'],['Development','Independent confirmation']):
        summary=json.loads((DIR/stage/'summary.json').read_text())
        groups=summary['models']
        n=groups['v5']['overall']['n']
        ax.set_title(f"{title}  ·  {n} scenes",fontsize=12,loc='left',fontweight='bold',pad=12)
        ax.set_xlim(0,1)
        ax.set_xticks([0,.25,.5,.75,1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(3.6,-.6)
        ys=list(range(4)) if stage=='t-dev' else [.65,2.35]
        ax.set_yticks(ys,[label.upper() for label in groups])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis='x',color='#e0e6eb')
        for y,(label,group) in zip(ys,groups.items()):
            overall=group['overall']
            lo,hi=overall['wilson95']
            wins=overall['successes']
            color={'v5':'#116b63','t10':'#305cad'}.get(label,'#738093')
            ax.plot([lo,hi],[y,y],lw=3,color=color,solid_capstyle='round')
            ax.plot(wins/n,y,'o',color=color,ms=9)
            x=lo-.035 if hi>.75 else hi+.035
            ax.text(x,y,f'{wins}/{n}  ({wins/n:.0%})',va='center',ha='right' if hi>.75 else 'left',
                    color=color,fontsize=10,fontweight='bold')
        ax.text(0,-.29,f"Seed {summary['seed']}",transform=ax.transAxes,color='#545f6d',fontsize=10)
    fig.text(.015,.92,'P5-T    /    Official stacking success',fontsize=16,fontweight='bold')
    fig.text(.975,.92,'Intervals show 95% Wilson limits',fontsize=10,ha='right',color='#545f6d')
    fig.savefig(ROOT/'figures/p5t_outcomes.png',dpi=160,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    draw()
