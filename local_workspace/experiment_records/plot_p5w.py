"""Generate a report figure from the verified W summary."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

def plot(data, path):
    models = ['v5','hybrid','weighted']
    labels = ['V5','Hybrid','Weighted Hybrid']
    groups = [data['models'][k] for k in models]
    fig, (left,right) = plt.subplots(1,2,figsize=(10,3.15),gridspec_kw={'width_ratios':[1,1.3]})
    fig.subplots_adjust(left=.16,right=.98,bottom=.26,top=.75,wspace=.18)
    for ax in (left,right):
        ax.set_ylim(2.5,-.5)
        ax.set_yticks(range(3), labels if ax==left else ['']*3)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e3e9f1')
    left.set_title('Official success   ·   95% Wilson CI',loc='left',fontweight='bold',fontsize=11,pad=12)
    right.set_title('Outcome by episode count',loc='left',fontweight='bold',fontsize=11,pad=12)
    left.set_xlim(0,1)
    left.xaxis.set_major_formatter(PercentFormatter(1))
    right.set_xlim(0,50)
    for i,stats in enumerate(groups):
        rate = stats['overall']
        lo,hi = rate['wilson95']
        x = rate['successes']/rate['n']
        left.plot([lo,hi],[i,i],lw=2.8,color='#167969')
        left.plot(x,i,'o',ms=9,color='#167969')
        left.text(hi+.035,i,f'{x:.0%}',va='center',fontweight='bold')
        pos = 0
        for k,label,color in [('success','Success','#167969'),('aligned, failed','Aligned, failed','#486488'),
                              ('lifted, never aligned','Lifted, never aligned','#af709e'),('not lifted','No lift','#c35b32')]:
            n=stats['classes'].get(k,0)
            right.barh(i,n,left=pos,color=color,label=label if i==0 else None,height=.62)
            if n:
                right.text(pos+n/2,i,str(n),ha='center',va='center',color='white',fontsize=10 if n>1 else 8,fontweight='bold')
            pos+=n
        assert pos==50
    fig.legend(loc='lower center',ncol=4,frameon=False,fontsize=10)
    fig.suptitle(f"Matched cup stacking trials    /    50 scenes per policy    /    seed {data['seed']}",fontsize=13,fontweight='bold')
    fig.savefig(path,dpi=180,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    plot(json.loads((root/'p5/analysis_w/summary.json').read_text()),root/'figures/p5w_outcomes.png')
