import time, platform
import torch, yaml
from training.losses import loss
from training.optimizer import setup
from training.checkpoint import save, load
from utils.config import run_dir, fingerprint
from utils.seed import seed
from utils.device import device
from utils.logger import dump, table
from data.dataloader import loaders
from data.normalization import fit, predict
from models.factory import build


def epoch(model, loader, n, c, dev, opt=None):
    model.train(opt is not None)
    sums = torch.zeros(3, device=dev)
    with torch.set_grad_enabled(model.training):
        for batch in loader:
            x, y, t = [batch[k].to(dev) for k in ('current', 'voltage', 'time')]
            out = predict(model, x, t, n)
            value = loss(out, y, n['voltage_std'], loader.dataset.sim['dt'], **c['loss'])
            if not torch.isfinite(value):
                raise FloatingPointError('Nonfinite loss')
            if model.training:
                opt.zero_grad(set_to_none=True)
                value.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), c['gradient_clip'], error_if_nonfinite=True)
                opt.step()
            err = (out.detach() - y).norm(dim=1)
            sums += torch.stack([
                value.detach() * len(x),
                (err / y.norm(dim=1)).sum(),
                err.square().sum() / y.shape[1]
            ])
    avg = (sums / len(loader.dataset)).tolist()
    return (avg[0], avg[1], avg[2] ** 0.5)


def train(c, resume=False):
    e, d, tr = (c['experiment'], c['data'], c['training'])
    dev = device(e)
    seed(e['seed'])
    root = run_dir(c)
    ck = root / 'checkpoints'
    hist = root / 'history'
    key = fingerprint(d['dataset_path'])
    if not resume and root.exists():
        raise FileExistsError(root)
    train_dl, val_dl = loaders(c, dev)
    n = fit(train_dl.dataset)
    model = build(**c['model']).to(dev)
    opt, sched = setup(model, tr)
    best = anchor = float('inf')
    rows = []
    stale = 0
    early = tr['early_stopping']
    if resume:
        state = load(ck / 'last.pt')
        if state['config'] != c or state['dataset_fingerprint'] != key:
            raise ValueError('Resume mismatch')
        model.load_state_dict(state['model_state_dict'])
        opt.load_state_dict(state['optimizer_state_dict'])
        sched.load_state_dict(state['scheduler_state_dict'])
        rows = state['history']
        best, best_epoch, stale, anchor = [state[k] for k in ('best_val_loss', 'best_epoch', 'stale', 'anchor')]
        torch.set_rng_state(state['rng_state'])
        if dev.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
    else:
        ck.mkdir(parents=True)
        hist.mkdir()
        (root / 'config.yaml').write_text(yaml.safe_dump(c))
        dump(root / 'normalization.json', dict(
            **n,
            source_split='train',
            source_protocols=d['train_protocols'],
            method='global_standard'
        ))
        params = sum((p.numel() * (2 if p.is_complex() else 1) for p in model.parameters()))
        (root / 'model_summary.txt').write_text(str(model) + f'\nReal scalar parameters: {params}\n')
        dump(root / 'metadata.json', dict(
            dataset_sha256=key,
            torch=str(torch.__version__),
            python=platform.python_version(),
            device=str(dev),
            parameters=params,
            train_size=len(train_dl.dataset),
            val_size=len(val_dl.dataset)
        ))
    for i in range(len(rows) + 1, tr['epochs'] + 1):
        if early['enabled'] and stale >= early['patience']:
            break
        start = time.perf_counter()
        lr = opt.param_groups[0]['lr']
        tl, rel, _ = epoch(model, train_dl, n, tr, dev, opt)
        vl, vr, rmse = epoch(model, val_dl, n, tr, dev)
        sched.step()
        rows.append(dict(
            epoch=i,
            train_loss=tl,
            val_loss=vl,
            train_rel_l2=rel,
            val_rel_l2=vr,
            val_rmse_mv=rmse,
            learning_rate=lr,
            epoch_time_sec=time.perf_counter() - start
        ))
        improved = vl < best
        if improved:
            best, best_epoch = (vl, i)
        stale += 1
        if vl < anchor - early['min_delta']:
            anchor, stale = (vl, 0)
        state = dict(
            config=c,
            epoch=i,
            history=rows,
            model_state_dict=model.state_dict(),
            optimizer_state_dict=opt.state_dict(),
            scheduler_state_dict=sched.state_dict(),
            normalization=n,
            dataset_fingerprint=key,
            best_val_loss=best,
            best_epoch=best_epoch,
            anchor=anchor,
            stale=stale,
            rng_state=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if dev.type == 'cuda' else []
        )
        if improved:
            save(ck / 'best.pt', state)
        if c['checkpoint']['save_interval'] and i % c['checkpoint']['save_interval'] == 0:
            save(ck / f'epoch_{i:04d}.pt', state)
        save(ck / 'last.pt', state)
        table(hist / 'training_history.csv', rows)
        msg = f'epoch {i} train={tl:.6f} val={vl:.6f} best={best_epoch}'
        print(msg, flush=True)
        with (root / 'training.log').open('a') as log:
            print(msg, file=log)
    summary = dict(
        best_epoch=best_epoch,
        best_val_loss=best,
        epochs=len(rows),
        seconds=sum((r['epoch_time_sec'] for r in rows)),
        early_stopped=len(rows) < tr['epochs'],
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if dev.type == 'cuda' else None
    )
    if c['visualization']['enabled']:
        from visualization.training_curves import curves
        curves(root, rows, c['visualization'])
    dump(hist / 'training_summary.json', summary)
    return root
