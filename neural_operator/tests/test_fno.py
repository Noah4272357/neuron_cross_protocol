import pytest
import torch
from models.fno import FNO1d


@pytest.mark.parametrize('padding', [0, 8])
def test_gradient(config, padding):
    net = FNO1d(modes=8, num_blocks=1, width=4, padding=padding)
    x = torch.randn(2, 31, 2)
    v = net(x)
    torch.testing.assert_close(v, net(x[:, :, 0], x[:, :, 1]))
    assert v.shape == (2, 31)
    v.square().mean().backward()
    assert net.blocks[0].conv.weights1.grad.abs().sum() > 0
