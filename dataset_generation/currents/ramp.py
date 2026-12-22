import numpy as np


def generate(rng, n, dt, cfg):
    direction = rng.choice(cfg['directions'], p=cfg['probabilities'])
    return direction*np.arange(n), dict(direction=direction)
