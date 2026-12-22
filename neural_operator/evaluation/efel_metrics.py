import numpy as np


def compare(t, y, p, start, stop):
    import efel
    features = ['peak_time', 'mean_frequency', 'ISI_CV', 'time_to_first_spike', 'all_ISI_values']
    efel.reset()
    efel.set_setting('strict_stiminterval', True)
    results = efel.get_feature_values(
        [dict(T=t, V=v, stim_start=[start], stim_end=[stop]) for v in np.vstack((y, p))],
        features,
        raise_warnings=False
    )
    for a, b in zip(results[:len(y)], results[len(y):]):
        row = {}
        for k in features:
            for label, d in [('true', a), ('pred', b)]:
                x = d[k]
                row[f'efel_{k}_{label}'] = float(np.mean(x)) if x is not None and len(x) else np.nan
            row[f'efel_{k}_mae'] = abs(row[f'efel_{k}_true'] - row[f'efel_{k}_pred'])
        yield row
