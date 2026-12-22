import time
from pathlib import Path
import h5py
import numpy as np
import torch
from data.dataset import NeuronDataset
from data.normalization import predict
from training.checkpoint import load
from models.factory import build
from utils.device import device
from utils.config import fingerprint
from utils.logger import dump, table
from evaluation.metrics import waveform, aggregate
from evaluation.spike_metrics import crossings, spikes, match
from evaluation.efel_metrics import compare


def score(ds, pred, group, ev, labels):
    t = ds.time
    y = ds.voltage.numpy()
    start = ds.sim['pre_stimulus']
    duration = ds.sim['stimulus_duration']
    end = start + duration
    group['sample_id'] = ds.ids
    for key, v in [('current', ds.current.numpy()), ('voltage_true', y), ('voltage_pred', pred)]:
        group.create_dataset(key, data=v, compression='lzf')
    for key in ('spike_times_true', 'spike_times_pred'):
        group.create_dataset(key, (len(ds),), dtype=h5py.vlen_dtype(np.dtype('float64')))
    features = compare(t, y, pred, start, end) if ev['use_efel'] else iter(({} for _ in ds.ids))
    rows = []
    for i, (v, p) in enumerate(zip(y, pred)):
        a, b = [crossings(z, t, start, end, ev['spike_threshold_mv']) for z in (v, p)]
        group['spike_times_true'][i] = a
        group['spike_times_pred'][i] = b
        r = dict(
            **labels,
            sample_id=int(ds.ids[i]),
            mu=ds.mu[i],
            sigma=ds.sigma[i],
            **waveform(v, p, t, a, b),
            **spikes(a, b, ev['spike_tolerance_ms'], duration),
            **next(features)
        )
        for tol in ev['sensitivity_tolerances_ms']:
            r[f'tp_{tol:g}ms'] = len(match(a, b, tol))
        rows.append(r)
    metrics = group.create_group('metrics')
    for k in rows[0]:
        if k not in labels and k != 'sample_id':
            dest = group if k.startswith('spike_count') else metrics
            dest[k] = np.asarray([r[k] for r in rows])
    return rows


@torch.inference_mode()
def evaluate(checkpoint, targets=None):
    checkpoint = Path(checkpoint)
    state = load(checkpoint)
    c = state['config']
    dev = device(c['experiment'])
    d, ev = (c['data'], c['evaluation'])
    if fingerprint(d['dataset_path']) != state['dataset_fingerprint']:
        raise ValueError('Dataset mismatch')
    model = build(**c['model'])
    model.load_state_dict(state['model_state_dict'])
    model.to(dev).eval()
    root = checkpoint.parents[1]
    out = root / ('evaluation' if checkpoint.name == 'best.pt' else 'evaluation_' + checkpoint.stem)
    out.mkdir(exist_ok=True)
    records, summary = ([], [])
    tmp = out / 'predictions.tmp'
    with h5py.File(tmp, 'w') as f:
        f.attrs.update(
            epoch=state['epoch'],
            dataset_sha256=state['dataset_fingerprint'],
            checkpoint_sha256=fingerprint(checkpoint)
        )
        for name in targets or d['test_protocols']:
            ds = NeuronDataset(d['dataset_path'], [name], 'test')
            f.attrs['duration_ms'] = ds.sim['stimulus_duration']
            if 'time' not in f:
                f['time'] = ds.time
            start = time.perf_counter()
            pred = torch.cat([predict(model, x.to(dev), ds.grid.expand(len(x), -1).to(dev), state['normalization']).cpu() for x in ds.current.split(ev['batch_size'])]).numpy()
            sec = time.perf_counter() - start
            if not np.isfinite(pred).all():
                raise ValueError('Nonfinite predictions')
            labels = dict(
                train_protocol='+'.join(d['train_protocols']),
                test_protocol=name,
                seed=c['experiment']['seed']
            )
            rows = score(ds, pred, f.create_group(name), ev, labels)
            records.extend(rows)
            scores = aggregate(rows)
            summary.append(dict(
                **labels,
                epoch=state['epoch'],
                n=len(ds),
                inference_ms_per_trial=sec * 1000 / len(ds),
                trials_per_second=len(ds) / sec,
                **scores
            ))
            print(
                name,
                'RMSE',
                scores['rmse_mv'],
                'F1',
                scores['spike_f1'],
                'TP FP FN',
                scores['tp'],
                scores['fp'],
                scores['fn']
            )
    tmp.replace(out / 'predictions.h5')
    table(out / 'per_sample_metrics.csv', records)
    table(out / 'metrics.csv', summary)
    dump(out / 'metrics.json', summary)
    return summary
