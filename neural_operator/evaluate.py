import argparse
from evaluation.evaluator import evaluate
from utils.config import FAMILIES


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--test-protocols', nargs='+', choices=FAMILIES)
    a = p.parse_args()
    evaluate(a.checkpoint, a.test_protocols)
