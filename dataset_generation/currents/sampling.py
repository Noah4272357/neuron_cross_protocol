import numpy as np
from utils.seed import stream


def sample(cfg):
    groups = {k: cfg['shared_parameters'][k] for k in ('weak','broad')}
    weights = [g['proportion'] for g in groups.values()]
    if min(weights) < 0 or not np.isclose(sum(weights), 1):
        raise ValueError('Invalid regime proportions')
    splits, rows = {}, []
    for i, name in enumerate(('train', 'val', 'test')):
        rng = stream(cfg['experiment']['seed'], 0, i)
        n = cfg['dataset']['num_' + name]
        if n <= 0:
            raise ValueError('Empty split')
        splits[name] = np.arange(len(rows), len(rows)+n)
        edges = np.rint(np.cumsum([0]+weights)*n).astype(int)
        block = []
        for (regime, group), size in zip(groups.items(), np.diff(edges)):
            block.extend(zip([regime.encode()]*size, rng.uniform(*group['mean'], size),
                             rng.uniform(*group['std'], size)))
        rng.shuffle(block)
        rows.extend(block)
    regime, mu, sigma = map(np.array, zip(*rows))
    if np.any(sigma <= 0):
        raise ValueError('Current SD must be positive')
    return dict(sample_id=np.arange(len(rows)), regime=regime, mu=mu, sigma=sigma), splits
