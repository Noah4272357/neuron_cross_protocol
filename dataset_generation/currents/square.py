import numpy as np


def generate(rng, n, dt, cfg):
    width = round(n*rng.uniform(*cfg['duty_ratio']))
    if not 0 < width < n:
        raise ValueError('Duty ratio produces a constant waveform')
    start = rng.integers(n-width+1) if cfg['random_onset'] else 0
    x = np.zeros(n)
    x[start:start+width] = 1
    return x, dict(onset=start*dt, duration=width*dt, duty_ratio=width/n)
