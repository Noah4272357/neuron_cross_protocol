from pathlib import Path
import pytest
import yaml


@pytest.fixture
def config():
    return yaml.safe_load((Path(__file__).parents[1]/'configs/dataset_a_debug.yaml').read_text())
