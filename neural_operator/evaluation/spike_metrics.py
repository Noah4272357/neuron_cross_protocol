import numpy as np
from scipy.optimize import linear_sum_assignment


def crossings(v, t, start, stop, threshold=0):
    idx = np.flatnonzero((v[:-1] < threshold) & (v[1:] >= threshold) & (t[:-1] >= start) & (t[:-1] < stop))
    return t[idx] + (threshold - v[idx]) / (v[idx + 1] - v[idx]) * (t[idx + 1] - t[idx])


def match(a, b, tol):
    # A forbidden edge costs more than every permitted edge combined.
    dist = np.abs(np.subtract.outer(a, b))
    i, j = linear_sum_assignment(np.where(dist <= tol, dist, (tol + 1) * (min(dist.shape) + 1)))
    return dist[i, j][dist[i, j] <= tol]


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan


def spikes(a, b, tol, duration):
    delta = match(a, b, tol)
    tp = len(delta)
    fp, fn = (len(b) - tp, len(a) - tp)
    return dict(
        spike_count_true=len(a),
        spike_count_pred=len(b),
        tp=tp,
        fp=fp,
        fn=fn,
        spike_f1=f1(tp, fp, fn),
        spike_time_mae_ms=delta.mean() if tp else np.nan,
        count_mae=abs(len(a) - len(b)),
        rate_mae_hz=1000 * abs(len(a) - len(b)) / duration,
        latency_mae_ms=abs(a[0] - b[0]) if len(a) and len(b) else np.nan
    )
