"""Reintegrate a small dataset with half the step, comparing aligned spikes."""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from currents.base import grid
from solvers.rk4 import solve


def spikes(v,dt):
    j = np.flatnonzero((v[:-1]<0)&(v[1:]>=0))
    return dt*(j-v[j]/(v[j+1]-v[j]))


def check(path):
    results = {}
    with h5py.File(path) as f:
        cfg = json.loads(f.attrs['config'])
        t,_,sub = grid(cfg['simulation'])
        for name in cfg['dataset']['protocols']:
            g = f[name]
            rmse, timing, mismatches = [], [], 0
            for i in range(0,len(g['current']),128):
                x = g['current'][i:i+128]
                v = g['voltage'][i:i+128].astype(float)
                ref = solve(x,cfg['neuron'],t[1],2*sub)['voltage']
                rmse.extend(np.sqrt(((ref-v)**2).mean(1)))
                for a,b in zip(v,ref):
                    ta,tb = spikes(a,t[1]),spikes(b,t[1])
                    if len(ta)!=len(tb):
                        mismatches += 1
                    else:
                        timing.extend(abs(ta-tb))
            results[name] = dict(trials=len(rmse),count_disagreements=mismatches,
                                 max_trial_rmse_mV=float(max(rmse)),
                                 max_spike_shift_ms=float(max(timing)) if timing else None)
    Path(path).with_name('convergence.json').write_text(json.dumps(results,indent=2))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True)
    print(check(parser.parse_args().dataset))
