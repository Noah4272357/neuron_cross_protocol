import numpy as np


def stream(seed, family, index=0):
    # Stable streams even if a protocol is omitted or batches change.
    return np.random.default_rng([seed, family, index])
