def loss(pred, y, scale, dt, name, derivative_weight=0):
    error = (pred - y) / scale
    if name == 'relative_l2':
        return ((pred - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-08)).mean()
    mse = error.square().mean()
    if name == 'mse':
        return mse
    if name == 'derivative':
        return mse + derivative_weight * (error.diff(dim=1) / dt).square().mean()
    raise ValueError(name)
