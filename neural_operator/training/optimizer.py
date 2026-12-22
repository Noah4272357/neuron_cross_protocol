import torch


def setup(model, c):
    opt = torch.optim.AdamW(model.parameters(), **c['optimizer'])
    return (opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, c['epochs'], eta_min=c['scheduler']['min_lr']))
