import argparse
import json
import logging
import platform
import time
from pathlib import Path
import h5py
import numpy as np
import yaml
from currents.base import FAMILIES, batch, grid
from currents.sampling import sample
from solvers.rk4 import solve
from utils.io import initialize, write, export_csv
from utils.metrics import statistics


def generate(cfg, resume=False):
    started = time.monotonic()
    d, s, o, p = (cfg[k] for k in ('dataset','simulation','output','neuron'))
    names = d['protocols']
    ou = cfg['currents']['ou']
    if not (names and set(names)<=FAMILIES.keys() and len(set(names))==len(names)
            and d['paired_sampling'] and d['batch_size']>0 and s['solver']=='rk4'
            and s['computation_dtype']=='float64' and p['model']=='hodgkin_huxley'
            and p['gate_init']=='steady_state' and ou['stationary_initialization']
            and ou['tau_distribution']=='log_uniform' and o['format']=='hdf5'
            and o['dtype'] in ('float32','float64')):
        raise ValueError('Unsupported Dataset A settings')
    t, window, sub = grid(s)
    shared, splits = sample(cfg)
    size = len(shared['mu'])
    root = Path(cfg['experiment']['output_dir'])
    path = root/'dataset.h5'
    root.mkdir(parents=True, exist_ok=True)
    if not resume and any(root.iterdir()):
        raise FileExistsError('Use an empty output directory or --resume')
    with h5py.File(path, 'r+' if resume else 'x') as f:
        if resume:
            if json.loads(f.attrs['config']) != cfg:
                raise ValueError('Resume configuration mismatch')
        else:
            initialize(f, cfg, shared, splits)
            (root/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
        logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                            handlers=[logging.FileHandler(root/'generation.log'), logging.StreamHandler()])
        for name in names:
            g = f[name]
            for start in range(int(g.attrs['rows_written']), size, d['batch_size']):
                stop = min(size, start+d['batch_size'])
                x, params = batch(name, cfg, shared, range(start,stop))
                states = solve(x,p,s['dt'],sub)
                if not o['save_gating_variables']:
                    states = {'voltage':states['voltage']}
                arrays = {k:v.astype(o['dtype']) for k,v in states.items()}
                write(g,start,dict(current=x, **arrays),cfg)
                write(g.require_group('parameters'),start,params,cfg)
                if o['save_statistics']:
                    stats = statistics(x,arrays['voltage'],window,s['dt'])
                    write(g.require_group('statistics'),start,stats,cfg)
                f.flush()
                g.attrs.modify('rows_written', stop)
                f.flush()
                logging.info('%s %d/%d',name,stop,size)
        if o['save_statistics']:
            export_csv(f,cfg,splits)
        f.attrs.modify('complete',True)
    meta = dict(dataset_name=cfg['experiment']['name'],schema_version='1.0',protocols=names,
                num_samples_per_protocol=size,total_samples=len(names)*size,num_time_points=len(t),
                duration_ms=s['duration'],dt_ms=s['dt'],internal_dt_ms=s['internal_dt'],
                solver=s['solver'],neuron_model=p['model'],seed=cfg['experiment']['seed'],
                storage_dtype=o['dtype'],paired_sampling=True,python=platform.python_version(),
                numpy=np.__version__,h5py=h5py.__version__,last_run_seconds=time.monotonic()-started)
    (root/'metadata.json').write_text(json.dumps(meta,indent=2))
    if o['run_validation']:
        from validate_dataset import validate
        logging.info('Validation %s',validate(path))
    if o['generate_figures']:
        from visualize_dataset import visualize
        visualize(path)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True,type=Path)
    parser.add_argument('--protocol', choices=FAMILIES)
    parser.add_argument('--output')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.protocol:
        cfg['dataset']['protocols'] = [args.protocol]
    if args.output:
        cfg['experiment']['output_dir'] = args.output
    print(generate(cfg,args.resume))
