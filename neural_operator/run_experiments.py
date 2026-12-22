import argparse, copy
from utils.config import run_dir, read, FAMILIES
from training.trainer import train
from evaluation.evaluator import evaluate
from evaluation.generalization import summarize
from visualization.predictions import visualize


def run(spec, dry):
    base = read(spec['base_config'])
    groups = {
        'single_protocol': [[x] for x in FAMILIES],
        'leave_one_out': [[y for y in FAMILIES if y != x] for x in FAMILIES],
        'mixed_protocol': [list(FAMILIES)]
    }[spec['design']]
    for names in groups:
        for seed in spec['seeds']:
            c = copy.deepcopy(base)
            c['experiment']['seed'] = seed
            c['data']['train_protocols'] = names
            root = run_dir(c)
            print(root)
            if dry:
                continue
            if root.exists() and read(root / 'config.yaml') != c:
                raise ValueError('Config conflict')
            if not (spec['skip_completed'] and (root / 'history/training_summary.json').exists()):
                train(c, resume=(root / 'checkpoints/last.pt').exists())
            if not (spec['skip_completed'] and (root / 'evaluation/metrics.json').exists()):
                evaluate(root / 'checkpoints/best.pt')
            if c['visualization']['enabled']:
                visualize(root)
    if not dry:
        summarize(base['experiment']['output_dir'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    run(read(a.config), a.dry_run)
