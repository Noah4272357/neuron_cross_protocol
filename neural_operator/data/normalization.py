def fit(ds):
    out = {}
    for k in ('current', 'voltage'):
        x = getattr(ds, k).double()
        out[k + '_mean'] = x.mean().item()
        out[k + '_std'] = x.std(correction=0).item()
        if not out[k + '_std'] > 0:
            raise ValueError('Invalid scale')
    return out


def predict(model, x, t, n):
    return model((x - n['current_mean']) / n['current_std'], t) * n['voltage_std'] + n['voltage_mean']
