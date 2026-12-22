import numpy as np
from visualization.training_curves import plt, save


def spike_plots(g, path, v, duration):
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, color, marker, offset in [('true', '#14718a', 'o', 0.15), ('pred', '#cc5127', 'x', -0.15)]:
        for i in range(min(len(g['sample_id']), 30)):
            x = g['spike_times_' + k][i]
            ax.scatter(
                x,
                np.full(len(x), i + offset),
                c=color,
                marker=marker,
                s=16,
                label=k if i == 0 else None
            )
    ax.legend()
    ax.set(xlabel='Time (ms)', ylabel='Test row', title='Spike times during stimulation')
    save(fig, path / 'spike_matching', v)
    fig, ax = plt.subplots()
    ax.hist(g['metrics/rmse_mv'][:], bins=12, color='#14718a')
    ax.set(xlabel='Voltage RMSE (mV)', ylabel='Trials')
    save(fig, path / 'error_distribution', v)
    fig, ax = plt.subplots()
    a, b = [g['spike_count_' + k][:] * 1000 / duration for k in ('true', 'pred')]
    ax.scatter(a, b, alpha=0.6)
    lim = max(1, a.max(), b.max())
    ax.plot([0, lim], [0, lim], '--', color='grey')
    ax.set(xlabel='HH rate (Hz)', ylabel='FNO rate (Hz)')
    save(fig, path / 'firing_rate_comparison', v)
