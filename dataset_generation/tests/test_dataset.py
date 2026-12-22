import h5py
import pytest
from generate_dataset import generate
from validate_dataset import validate


def test_resume(config,tmp_path):
    config['simulation'].update(duration=4,pre_stimulus=1,stimulus_duration=2,post_stimulus=1)
    config['experiment']['output_dir']=str(tmp_path)
    config['dataset'].update(protocols=['ou'],batch_size=32)
    config['output']['generate_figures']=False
    path = generate(config)
    original = validate(path)
    with pytest.raises(FileExistsError):
        generate(config)
    with h5py.File(path,'r+') as f:
        f.attrs['complete']=False
        f['ou'].attrs['rows_written']=32
        f['ou/current'][32:]=0
    generate(config,True)
    assert validate(path)==original
    config['experiment']['seed']+=1
    with pytest.raises(ValueError):
        generate(config,True)
