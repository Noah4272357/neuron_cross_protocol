import numpy as np
from currents import square, ramp, triangle, ou
from utils.seed import stream

FAMILIES = dict(square=square, ramp=ramp, triangle=triangle, ou=ou)


def grid(s):
    def bins(t, dt):
        k = round(t/dt)
        if k <= 0 or not np.isclose(k*dt, t, rtol=0, atol=1e-10):
            raise ValueError('Time settings must be positive and grid aligned')
        return k
    dt = s['dt']
    pre, n, post = [bins(s[k], dt) for k in ('pre_stimulus','stimulus_duration','post_stimulus')]
    if pre+n+post != bins(s['duration'], dt):
        raise ValueError('Inconsistent duration')
    return np.arange(pre+n+post)*dt, slice(pre, pre+n), bins(dt, s['internal_dt'])


def batch(name, cfg, shared, ids):
    t, window, _ = grid(cfg['simulation'])
    dt, n = t[1], window.stop-window.start
    currents = np.zeros((len(ids), len(t)), dtype=cfg['output']['dtype'])
    params = {}
    for j, i in enumerate(ids):
        rng = stream(cfg['experiment']['seed'], list(FAMILIES).index(name)+1, int(i))
        x, p = FAMILIES[name].generate(rng, n, dt, cfg['currents'][name])
        if name != 'ou':
            x = (x-x.mean())/x.std()
        v = shared['mu'][i]+shared['sigma'][i]*x
        if name == 'square':
            p.update(I_low=v.min(), I_high=v.max())
        elif name == 'ramp':
            p.update(I_start=v[0], I_end=v[-1], slope=(v[-1]-v[0])/((n-1)*dt))
        currents[j, window] = v
        for key, value in p.items():
            params.setdefault(key, []).append(value)
    return currents, {k:np.asarray(v) for k,v in params.items()}
