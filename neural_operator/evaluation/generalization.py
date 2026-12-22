from pathlib import Path
import json
import h5py
import numpy as np
from utils.logger import table
from utils.config import FAMILIES, read
from visualization.generalization_matrix import matrix
METRICS = ('relative_l2', 'rmse_mv', 'spike_f1', 'rate_mae_hz', 'spike_time_mae_ms')


def bootstrap(data, reps):
    # Identical ID and seed draws across cells with the same test cohort.
    s, n, _ = data.shape
    rng = np.random.default_rng(42)
    values = []
    for _ in range(reps):
        seed = rng.integers(s, size=s)
        ids = rng.integers(n, size=n)
        tp, fp, fn, rel, rmse, rate, timing = data[seed][:, ids].transpose(2, 0, 1)
        matches = tp.sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            f1 = 2 * matches / (2 * matches + fp.sum(1) + fn.sum(1))
            mae = np.nansum(timing * tp, axis=1) / matches
        values.append([rel.mean(), rmse.mean(), np.mean(f1), rate.mean(), mae.mean()])
    return np.array(values)


def summarize(root, reps=1000):
    root = Path(root)
    out = root / 'summary'
    for k in ['matrices', 'tables', 'figures']:
        (out / k).mkdir(parents=True, exist_ok=True)
    records, raw, cohorts = ({}, {}, set())
    for path in sorted(root.glob('*/seed_*/evaluation/metrics.json')):
        run = path.parents[1]
        cfg = read(run / 'config.yaml')
        with h5py.File(path.with_name('predictions.h5')) as f:
            cohorts.add((
                f.attrs['dataset_sha256'],
                json.dumps(cfg['model'], sort_keys=True),
                json.dumps(cfg['evaluation'], sort_keys=True)
            ))
            for row in json.loads(path.read_text()):
                key = (row['train_protocol'], row['test_protocol'])
                records.setdefault(key, []).append(row)
                g = f[key[1]]
                cols = ['tp', 'fp', 'fn', 'relative_l2', 'rmse_mv', 'rate_mae_hz', 'spike_time_mae_ms']
                raw.setdefault(key, {})[row['seed']] = np.column_stack([g['metrics/' + k][:] for k in cols])
    if len(cohorts) != 1:
        raise ValueError('Need one consistent dataset, architecture and evaluation configuration')
    table(out / 'all_metrics.csv', [r for rows in records.values() for r in rows])
    means, draws, intervals = ({}, {}, [])
    for key, rows in records.items():
        means[key] = dict(train=key[0], test=key[1], seeds=len(rows))
        for k in METRICS:
            vals = [r[k] for r in rows if r[k] is not None]
            means[key][k] = np.mean(vals) if vals else np.nan
        draws[key] = bootstrap(np.stack([raw[key][s] for s in sorted(raw[key])]), reps)
    for (a, b), m in means.items():
        diag = (b, b)
        comparable = diag in means and raw[a, b].keys() == raw[diag].keys()
        m['transfer_penalty'] = means[diag]['spike_f1'] - m['spike_f1'] if comparable else np.nan
        m['l2_penalty'] = m['relative_l2'] - means[diag]['relative_l2'] if comparable else np.nan
        samples = dict(zip(METRICS, draws[a, b].T))
        if comparable:
            samples['transfer_penalty'] = draws[diag][:, 2] - samples['spike_f1']
            samples['l2_penalty'] = samples['relative_l2'] - draws[diag][:, 0]
        for k, x in samples.items():
            valid = x[np.isfinite(x)]
            lo, hi = np.percentile(valid, [2.5, 97.5]) if len(valid) else (None, None)
            intervals.append(dict(
                train=a,
                test=b,
                metric=k,
                low=lo,
                high=hi,
                valid_draws=len(valid),
                seeds=m['seeds']
            ))
    table(out / 'aggregated_metrics.csv', list(means.values()))
    table(out / 'confidence_intervals.csv', intervals)
    targets = [t for t in FAMILIES if any((b == t for a, b in means))]
    sources = sorted({a for a, b in means}, key=lambda p: FAMILIES.index(p) if p in FAMILIES else 4)
    for k in (*METRICS, 'transfer_penalty', 'l2_penalty', 'asymmetry'):

        def get(a, b):
            if k == 'asymmetry':
                return means.get((a, b), {}).get('transfer_penalty', np.nan) - means.get((b, a), {}).get('transfer_penalty', np.nan)
            return means.get((a, b), {}).get(k, np.nan)
        arr = np.array([[get(a, b) for b in targets] for a in sources])
        if not np.isfinite(arr).any():
            continue
        table(out / 'matrices' / (k + '.csv'), [
            dict(train=a, **dict(zip(targets, row))) for a,
            row in zip(sources, arr)
        ])
        matrix(arr, sources, targets, k.replace('_', ' '), out / 'figures' / k)
    tex = out / 'tables'
    for file, cols in [('generalization_results', ['relative_l2', 'spike_f1', 'transfer_penalty']), ('electrophysiology_results', ['rate_mae_hz', 'spike_time_mae_ms']), ('computational_cost', ['inference_ms_per_trial', 'trials_per_second'])]:
        lines = [
            '\\begin{tabular}{ll' + 'r' * len(cols) + '}',
            'Train & Test & ' + ' & '.join((k.replace('_', ' ') for k in cols)) + ' \\\\'
        ]
        for key, m in means.items():
            vals = []
            for col in cols:
                x = m[col] if col in m else np.mean([r[col] for r in records[key]])
                vals.append(f'{x:.4f}' if np.isfinite(x) else '--')
            lines.append(' & '.join([*key, *vals]) + ' \\\\')
        (tex / (file + '.tex')).write_text('\n'.join(lines + ['\\end{tabular}']))
    # Rank only when every ordered protocol pair has the same cohort of seeds.
    pairs = [(a, b) for a in FAMILIES for b in FAMILIES]
    if all((k in raw and raw[k].keys() == raw[pairs[0]].keys() for k in pairs)):
        ranking = []
        for a in FAMILIES:
            others = [means[a, b] for b in FAMILIES if a != b]
            ranking.append(dict(
                train=a,
                mean_ood_f1=np.mean([r['spike_f1'] for r in others]),
                mean_f1_penalty=np.mean([r['transfer_penalty'] for r in others])
            ))
        ranking.sort(key=lambda r: r['mean_f1_penalty'])
        table(out / 'protocol_ranking.csv', ranking)
        matrix(
            np.array([[r['mean_f1_penalty']] for r in ranking]),
            [r['train'] for r in ranking],
            ['Other protocols'],
            'Mean off-diagonal F1 penalty',
            out / 'figures/protocol_ranking'
        )
