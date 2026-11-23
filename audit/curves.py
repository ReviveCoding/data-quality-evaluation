"""Plot empirical reference-budget curves and damage trade-offs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from images import OUT
def draw():
    methods={'joint':('Three-state','#126257','o','-'),'two_stage':('Two-stage','#dd7b26','s','--'),'aum_full_budget':('AUM review','#473c87','^','-.'),'cl_full_budget':('CL review','#3975a0','D',':'),'random_full_budget':('Random review','#69757c','x','--')}
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout='constrained',sharey=False)
    for ax,(n,v,title) in zip(axes,[(100,'noisy_label','CIFAR-100N · fine'),(10,'random_label1','CIFAR-10N · random 1')]):
        d=pd.read_csv(OUT/f'policy_{n}_{v}.csv')
        for m,(label,color,marker,style) in methods.items():
            z=d[d.method.eq(m)].groupby('budget').net_per_1000.mean()
            ax.plot(z.index*100,z,label=label,color=color,marker=marker,linestyle=style,lw=1.8,markersize=5)
        ax.set_title(title,loc='left',fontweight='bold')
        ax.set_xlabel('Reference queries (% of unique training images)')
        ax.set_xticks([1,2,5,10]);ax.set_axisbelow(True);ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Net corrected labels per 1,000 images')
    axes[1].legend(loc='best',frameon=False,fontsize=8)
    fig.savefig(OUT/'budget_curves.png',dpi=180);plt.close(fig)
if __name__=='__main__':draw()
