import csv
import json
from pathlib import Path
import numpy as np
from currents.base import grid


def initialize(f, cfg, shared, splits):
    f.attrs.update(config=json.dumps(cfg, sort_keys=True), schema_version='1.0', complete=False)
    f['time'] = grid(cfg['simulation'])[0]
    f['time'].attrs['units'] = 'ms'
    for name, values in [('shared',shared),('splits',splits)]:
        g = f.create_group(name)
        for k,v in values.items():
            g[k] = v
    for name in cfg['dataset']['protocols']:
        f.create_group(name).attrs['rows_written'] = 0


def write(group, start, data, cfg):
    n = len(group.file['time'])
    size = len(group.file['shared/sample_id'])
    for k,v in data.items():
        if k not in group:
            shape = (size,)+v.shape[1:]
            opts = {}
            if v.ndim == 2:
                opts = dict(chunks=(min(16,size),n), compression=cfg['output']['compression'], shuffle=True)
            ds = group.create_dataset(k, shape, dtype=v.dtype, **opts)
            if v.ndim == 2:
                ds.attrs['units'] = {'current':'uA/cm^2','voltage':'mV'}.get(k,'1')
        group[k][start:start+len(v)] = v


def export_csv(f, cfg, splits):
    ids = f['shared/sample_id'][:]
    labels = np.empty(len(ids), dtype='U5')
    for split, idx in splits.items():
        labels[idx] = split
    with (Path(f.filename).parent/'statistics.csv').open('w', newline='') as file:
        w = csv.writer(file)
        for j,name in enumerate(cfg['dataset']['protocols']):
            g = f[name+'/statistics']
            if j == 0:
                w.writerow(['sample_id','split','protocol','mu','sigma',*g.keys()])
            w.writerows(zip(ids, labels, [name]*len(ids), f['shared/mu'][:], f['shared/sigma'][:],
                            *(g[k][:] for k in g)))
