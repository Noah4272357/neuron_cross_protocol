import numpy as np


def allocate(ids, names, split, seed):
    # One row per paired ID keeps mixed training budgets equal.
    if split == 'train' and len(names) > 1:
        parts = np.array_split(np.random.default_rng(seed).permutation(ids), len(names))
        return [(name, np.sort(part)) for name, part in zip(names, parts)]
    return [(name, np.sort(ids)) for name in names]
