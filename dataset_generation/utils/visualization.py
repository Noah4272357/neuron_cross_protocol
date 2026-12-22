import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COLORS = dict(square='#09658b',ramp='#ad571d',triangle='#00826b',ou='#7251aa')


def panels(names, cols, title):
    fig,axes = plt.subplots(len(names),cols,figsize=(11,len(names)*1.95+0.8),
                            squeeze=False, layout='constrained')
    fig.suptitle(title, fontsize=15, fontweight='bold', color='#173552')
    for row,name in zip(axes,names):
        for ax in row:
            ax.spines[['top','right']].set_visible(False)
            ax.grid(alpha=.15)
            ax.tick_params(labelsize=8)
        row[0].set_ylabel(name.upper(), color=COLORS[name], fontweight='bold')
    return fig,axes


def save(fig, root, key):
    fig.savefig(root/(key+'.png'), dpi=145)
    plt.close(fig)
