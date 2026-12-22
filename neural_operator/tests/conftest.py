from pathlib import Path
import pytest
import torch
from utils.config import read


@pytest.fixture
def config(tmp_path):
    base = Path(__file__).resolve().parents[1]
    c = read(base / 'configs/fno_debug.yaml')
    c['data']['dataset_path'] = str(base.parent / c['data']['dataset_path'])
    c['experiment'].update(output_dir=str(tmp_path), device='cpu', cpu_threads=2)
    c['visualization']['enabled'] = False
    c['training']['epochs'] = 2
    c['checkpoint']['save_interval'] = 1
    c['model'].update(width=4, num_blocks=1, modes=8)
    torch.set_num_threads(2)
    return c
