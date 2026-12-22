import h5py, json, torch
import numpy as np
from data.sampling import allocate


class NeuronDataset(torch.utils.data.Dataset):

    def __init__(self, path, protocols, split, seed=42):
        with h5py.File(path) as f:
            if not f.attrs['complete']:
                raise ValueError('Incomplete data')
            self.time = f['time'][:]
            self.sim = json.loads(f.attrs['config'])['simulation']
            all_ids = np.concatenate([f['splits/' + s][:] for s in ('train', 'val', 'test')])
            if not np.array_equal(np.sort(all_ids), np.arange(len(f['shared/sample_id']))):
                raise ValueError('Invalid splits')
            parts = allocate(f['splits/' + split][:], protocols, split, seed)
            self.ids = np.concatenate([i for _, i in parts])
            self.names = [p for p, idx in parts for _ in idx]
            for k in ('current', 'voltage'):
                values = np.concatenate([f[p + '/' + k][idx] for p, idx in parts])
                setattr(self, k, torch.from_numpy(values).float())
            self.mu = f['shared/mu'][:][self.ids]
            self.sigma = f['shared/sigma'][:][self.ids]
        self.grid = torch.linspace(0, 1, len(self.time))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return dict(
            current=self.current[i],
            voltage=self.voltage[i],
            time=self.grid,
            sample_id=self.ids[i],
            protocol=self.names[i]
        )
