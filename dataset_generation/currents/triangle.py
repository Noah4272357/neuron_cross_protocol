import numpy as np


def generate(rng, n, dt, cfg):
    cycles = rng.integers(*cfg['num_cycles'], endpoint=True)
    if not 1 <= cycles < n/2:
        raise ValueError('Invalid triangle frequency')
    phase = rng.uniform(*cfg['phase'])
    x = 1-4*np.abs((cycles*np.arange(n)/n+phase) % 1 - .5)
    return x, dict(num_cycles=cycles, phase=phase, frequency=1000*cycles/(n*dt))
