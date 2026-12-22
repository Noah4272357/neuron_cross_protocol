import argparse
from utils.config import read
from training.trainer import train


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--train-protocol', nargs='+')
    p.add_argument('--seed', type=int)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    c = read(a.config)
    if a.train_protocol:
        c['data']['train_protocols'] = a.train_protocol
    if a.seed is not None:
        c['experiment']['seed'] = a.seed
    print(train(c, a.resume))
