from data.dataset import NeuronDataset
from torch.utils.data import DataLoader


def loaders(c, dev):
    d = c['data']
    for split in ('train', 'val'):
        ds = NeuronDataset(d['dataset_path'], d['train_protocols'], split, c['experiment']['seed'])
        yield DataLoader(
            ds,
            batch_size=d['batch_size'],
            shuffle=split == 'train',
            num_workers=d['num_workers'],
            pin_memory=d['pin_memory'] and dev.type == 'cuda'
        )
