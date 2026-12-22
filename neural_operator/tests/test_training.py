import shutil
import h5py
import numpy as np
import torch
from training.trainer import train
from training.checkpoint import load
from evaluation.evaluator import evaluate


def test_resume_and_evaluation(config):
    root = train(config)
    ck = root / 'checkpoints'
    original = load(ck / 'last.pt')
    shutil.copyfile(ck / 'epoch_0001.pt', ck / 'last.pt')
    train(config, resume=True)
    for k, x in load(ck / 'last.pt')['model_state_dict'].items():
        torch.testing.assert_close(original['model_state_dict'][k], x, rtol=0, atol=0)
    reports = evaluate(ck / 'best.pt')
    assert len(reports) == 4
    with h5py.File(config['data']['dataset_path']) as src, h5py.File(root / 'evaluation/predictions.h5') as f:
        ids = src['splits/test'][:]
        for r in reports:
            k = r['test_protocol']
            np.testing.assert_array_equal(f[k + '/sample_id'][:], ids)
            np.testing.assert_array_equal(f[k + '/spike_count_true'][:], src[k + '/statistics/spike_count'][ids])
            assert f[k + '/voltage_pred'].shape == (12, 2000)


def test_batch_summary(config, tmp_path):
    import yaml
    from run_experiments import run
    config['training']['epochs'] = 1
    config['evaluation']['use_efel'] = False
    base = tmp_path / 'base.yaml'
    base.write_text(yaml.safe_dump(config))
    run(dict(base_config=base, design='single_protocol', seeds=[42], skip_completed=True), False)
    summary = tmp_path / 'summary'
    assert len((summary / 'all_metrics.csv').read_text().splitlines()) == 17
    assert (summary / 'protocol_ranking.csv').exists()
    assert (summary / 'matrices/asymmetry.csv').exists()
