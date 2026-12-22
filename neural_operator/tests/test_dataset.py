import h5py
import numpy as np
from data.dataloader import loaders
from data.normalization import fit
from data.dataset import NeuronDataset
from utils.device import device


def test_train_scaling(config):
    train, val = loaders(config, device(config['experiment']))
    path = config['data']['dataset_path']
    assert not set(train.dataset.ids) & set(val.dataset.ids)
    with h5py.File(path) as f:
        x = f['square/current'][f['splits/train'][:]].astype(float)
        np.testing.assert_allclose(fit(train.dataset)['current_std'], x.std())
    mixed = NeuronDataset(path, ['square', 'ou'], 'train')
    assert len(set(mixed.ids)) == 40 and mixed.names.count('ou') == 20
