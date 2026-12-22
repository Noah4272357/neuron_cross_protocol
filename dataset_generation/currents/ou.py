import numpy as np


def generate(rng, n, dt, cfg):
    tau = np.exp(rng.uniform(*np.log(cfg['tau'])))
    seed = rng.integers(2**63-1)
    x = np.random.default_rng(seed).standard_normal(n)
    a, b = np.exp(-dt/tau), np.sqrt(-np.expm1(-2*dt/tau))
    for j in range(1, n):
        x[j] = a*x[j-1] + b*x[j]
    return x, dict(tau=tau, seed=seed)
