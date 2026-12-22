import torch


def device(e):
    torch.set_num_threads(e['cpu_threads'])
    name = e['device']
    return torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if name == 'auto' else name)
