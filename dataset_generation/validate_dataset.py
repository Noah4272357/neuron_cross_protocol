import argparse
import json
from pathlib import Path
import h5py
import numpy as np
from currents.base import batch, grid
from currents.sampling import sample
from utils.metrics import statistics


def validate(path):
    report = {}
    with h5py.File(path) as f:
        cfg = json.loads(f.attrs['config'])
        t,w,_ = grid(cfg['simulation'])
        shared,splits = sample(cfg)
        if not f.attrs['complete']:
            raise ValueError('Incomplete dataset')
        np.testing.assert_array_equal(t,f['time'][:])
        for prefix, vals in [('shared',shared),('splits',splits)]:
            for k,v in vals.items():
                np.testing.assert_array_equal(v,f[prefix+'/'+k][:])
        n = len(shared['mu'])
        for name in cfg['dataset']['protocols']:
            g = f[name]
            counts = []
            bounds = [np.inf,-np.inf]
            fields = ['voltage','current']
            if cfg['output']['save_gating_variables']:
                fields += ['m','h','n']
            if g.attrs['rows_written'] != n or any(g[k].shape != (n,len(t)) for k in fields):
                raise ValueError('Incomplete '+name)
            for i in range(0,n,128):
                sl = slice(i,min(i+128,n))
                x,v = g['current'][sl],g['voltage'][sl]
                expected, params = batch(name,cfg,shared,range(i,sl.stop))
                np.testing.assert_array_equal(x,expected)
                for k,values in params.items():
                    np.testing.assert_array_equal(values,g['parameters/'+k][sl])
                if not np.isfinite(v).all() or not np.isfinite(x).all() or x[:,:w.start].any() or x[:,w.stop:].any():
                    raise ValueError('Invalid trace')
                np.testing.assert_allclose(v[:,0],cfg['neuron']['V_init'])
                for k in fields[2:]:
                    gate = g[k][sl]
                    if not ((gate>=0)&(gate<=1)).all():
                        raise ValueError('Invalid gate '+k)
                stats = statistics(x,v,w,t[1])
                if name!='ou':
                    for key,target in [('current_mean','mu'),('current_std','sigma')]:
                        np.testing.assert_allclose(stats[key],shared[target][sl],atol=1e-6)
                if cfg['output']['save_statistics']:
                    for k,a in stats.items():
                        np.testing.assert_allclose(a,g['statistics/'+k][sl],equal_nan=True)
                counts.extend(stats['spike_count'])
                bounds = [min(bounds[0],float(v.min())),max(bounds[1],float(v.max()))]
            c = np.array(counts)
            report[name] = dict(silent=int(sum(c==0)),single=int(sum(c==1)),multiple=int(sum(c>1)),
                                mean_spikes=float(c.mean()),voltage_range_mV=bounds)
    Path(path).with_name('validation.json').write_text(json.dumps(report,indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',required=True)
    print(validate(parser.parse_args().dataset))
