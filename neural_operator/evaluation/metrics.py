import numpy as np
from evaluation.spike_metrics import f1


def waveform(v, p, t, a, b):
    e = p.astype(float) - v
    mask = np.ones(len(t), bool)
    for s in np.r_[a, b]:
        mask &= (t < s - 2) | (t > s + 3)
    return dict(
        relative_l2=np.linalg.norm(e) / np.linalg.norm(v),
        rmse_mv=np.sqrt(np.mean(e ** 2)),
        mae_mv=np.abs(e).mean(),
        max_error_mv=np.abs(e).max(),
        subthreshold_rmse_mv=np.sqrt(np.mean(e[mask] ** 2)) if mask.any() else np.nan
    )


def aggregate(rows):
    out = {}
    for k in rows[0]:
        if k in ('sample_id', 'train_protocol', 'test_protocol', 'seed', 'mu', 'sigma', 'spike_count_true', 'spike_count_pred'):
            continue
        x = np.array([r[k] for r in rows])
        if k in ('tp', 'fp', 'fn') or k.startswith('tp_'):
            out[k] = int(x.sum())
        else:
            valid = x[np.isfinite(x)]
            out[k] = float(valid.mean()) if len(valid) else None
            out[k + '_n'] = len(valid)
    tp, fp, fn = [out[k] for k in ('tp', 'fp', 'fn')]
    out.pop('spike_f1_n')
    out['spike_f1'] = f1(tp, fp, fn) if tp + fp + fn else None
    out['precision'] = tp / (tp + fp) if tp + fp else None
    out['recall'] = tp / (tp + fn) if tp + fn else None
    out['spike_time_mae_ms'] = sum((r['tp'] * r['spike_time_mae_ms'] for r in rows if r['tp'])) / tp if tp else None
    out['spike_time_mae_ms_n'] = tp
    for k in list(out):
        if k.startswith('tp_'):
            out['f1_' + k[3:]] = 2 * out[k] / (2 * tp + fp + fn) if tp + fp + fn else None
    silent = [r for r in rows if not r['spike_count_true']]
    out['silent_n'] = len(silent)
    out['silent_false_rate'] = sum((r['spike_count_pred'] > 0 for r in silent)) / len(silent) if silent else None
    out['missed_firing_trials'] = sum((r['spike_count_true'] > 0 and (not r['spike_count_pred']) for r in rows))
    return out
