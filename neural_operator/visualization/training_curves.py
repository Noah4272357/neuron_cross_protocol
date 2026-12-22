import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def save(fig, path, v):
    path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in v['formats']:
        fig.savefig(path.with_suffix('.' + fmt), dpi=v['dpi'], bbox_inches='tight')
    plt.close(fig)


def curves(root, rows, v):
    for name, key in [('loss_curve', 'loss'), ('relative_l2_curve', 'rel_l2'), ('learning_rate', 'learning_rate')]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for k, color in zip([key] if key == 'learning_rate' else ['train_' + key, 'val_' + key], ['#126787', '#cb632a']):
            ax.plot([int(r['epoch']) for r in rows], [float(r[k]) for r in rows], label=k, color=color)
        ax.set(xlabel='Epoch', ylabel=key.replace('_', ' '), title=root.parent.name + ' training')
        ax.legend()
        ax.grid(alpha=0.2)
        save(fig, root / 'figures/training' / name, v)
