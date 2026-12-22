from models.fno import FNO1d


def build(name, **kwargs):
    return {'fno1d': FNO1d}[name](**kwargs)
