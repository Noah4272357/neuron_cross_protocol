from pathlib import Path
import yaml, hashlib
FAMILIES = ('square', 'ramp', 'triangle', 'ou')


def read(path):
    return yaml.safe_load(Path(path).read_text())


def run_dir(c):
    e = c['experiment']
    names = c['data']['train_protocols']
    if not names or len(set(names)) != len(names) or (not set(names) <= set(FAMILIES)):
        raise ValueError(names)
    return Path(e['output_dir']) / '+'.join(names) / f"seed_{e['seed']}"


def fingerprint(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
