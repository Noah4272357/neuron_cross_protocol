import torch


def save(path, state):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, weights_only=True, map_location='cpu')
