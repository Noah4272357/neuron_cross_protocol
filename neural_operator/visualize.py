import argparse
from visualization.predictions import visualize


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', required=True)
    visualize(p.parse_args().run_dir)
