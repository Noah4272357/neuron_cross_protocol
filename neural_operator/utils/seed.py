import torch, random
import numpy as np


def seed(n):
    torch.manual_seed(n)
    random.seed(n)
    np.random.seed(n)
