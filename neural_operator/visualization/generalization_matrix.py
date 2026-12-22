import numpy as np
from visualization.training_curves import plt, save


def matrix(values, sources, targets, title, path):
    fig, ax = plt.subplots(figsize=(7, max(2.6, 0.8 * len(sources) + 1.4)), layout='constrained')
    im = ax.imshow(values, aspect='auto', cmap='Blues')
    ax.set_xticks(range(len(targets)), targets)
    ax.set_yticks(range(len(sources)), sources)
    ax.set(title=title, xlabel='Test protocol', ylabel='Training protocol')
    for (i, j), x in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f'{x:.3f}' if np.isfinite(x) else '—',
            ha='center',
            va='center',
            color='white' if np.isfinite(x) and im.norm(x) > 0.55 else '#163044'
        )
    fig.colorbar(im, ax=ax, shrink=0.8)
    save(fig, path, dict(formats=['pdf', 'png'], dpi=160))
