import argparse
from evaluation.generalization import summarize


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--runs-dir', required=True)
    summarize(p.parse_args().runs_dir)
