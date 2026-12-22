from pathlib import Path
import csv, json
import numpy as np
import h5py
from utils.config import read
from visualization.training_curves import plt, save, curves
from visualization.spike_analysis import spike_plots


def traces(f, pairs, path, v, title):
    fig, axes = plt.subplots(
        len(pairs),
        2,
        figsize=(11, 2 * len(pairs)),
        squeeze=False,
        layout='constrained'
    )
    t = f['time'][:]
    for row, (name, i) in zip(axes, pairs):
        g = f[name]
        row[0].plot(t, g['current'][i], color='#14718a', lw=1)
        row[0].set_ylabel(f"{name} · {g['sample_id'][i]}")
        row[1].plot(t, g['voltage_true'][i], label='HH', lw=1.1, color='#15456b')
        row[1].plot(t, g['voltage_pred'][i], label='FNO', lw=1.2, color='#cc5127')
        for ax in row:
            ax.set_xlim(t[0], t[-1])
            ax.spines[['top', 'right']].set_visible(False)
    axes[0, 0].set_title('Injected current (µA/cm²)')
    axes[0, 1].set_title('Membrane voltage (mV)')
    axes[0, 1].legend(loc='upper right', ncol=2)
    for ax in axes[-1]:
        ax.set_xlabel('Time (ms)')
    fig.suptitle(title, weight='bold')
    save(fig, path, v)


def visualize(root):
    root = Path(root)
    c = read(root / 'config.yaml')
    v = c['visualization']
    with (root / 'history/training_history.csv').open() as file:
        curves(root, list(csv.DictReader(file)), v)
    out = root / 'figures'
    comp = out / 'comparison'
    scores = json.loads((root / 'evaluation/metrics.json').read_text())
    names = [s['test_protocol'] for s in scores]
    with h5py.File(root / 'evaluation/predictions.h5') as f:
        for name in names:
            g = f[name]
            order = np.argsort(g['metrics/rmse_mv'][:])
            idx = order[np.linspace(0, len(order) - 1, min(len(order), v['num_examples']), dtype=int)]
            traces(
                f,
                [(name, i) for i in idx],
                out / name / 'prediction_examples',
                v,
                'Test trials ordered by voltage RMSE'
            )
            spike_plots(g, out / name, v, f.attrs['duration_ms'])
        # Use the same ID across protocols, chosen by nominal drive alone.
        m = f[names[0] + '/metrics']
        i = np.argmin((m['mu'][:] - 6) ** 2 + (m['sigma'][:] - 3) ** 2)
        traces(
            f,
            [(name, i) for name in names],
            comp / 'protocol_predictions',
            v,
            'FNO trained on ' + scores[0]['train_protocol'] + ' · paired test example'
        )
        fig, ax = plt.subplots()
        ax.boxplot([f[n + '/metrics/rmse_mv'][:] for n in names], tick_labels=names)
        ax.set_ylabel('Voltage RMSE (mV)')
        save(fig, comp / 'protocol_error_distribution', v)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, k, label in zip(axes, ['rmse_mv', 'spike_f1'], ['Mean trial RMSE (mV)', 'Pooled spike F1']):
        ax.bar(names, [s[k] if s[k] is not None else np.nan for s in scores], color='#14718a')
        ax.set_title(label)
        if k == 'spike_f1':
            ax.set_ylim(0, 1)
    save(fig, comp / 'protocol_metrics', v)
