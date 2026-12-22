"""Residual temporal FNO adapted from the supplied neuron_model_operator model."""
import torch
from torch import nn
import torch.nn.functional as F


class SpectralConv1d(nn.Module):

    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.modes = modes
        self.weights1 = nn.Parameter(torch.rand(in_channels, out_channels, modes, dtype=torch.cfloat) / (in_channels * out_channels))

    def forward(self, x):
        z = torch.fft.rfft(x)
        if not 0 < self.modes <= z.size(-1):
            raise ValueError('Fourier modes outside padded spectrum')
        out = z.new_zeros(len(x), self.weights1.shape[1], z.size(-1))
        out[:, :, :self.modes] = torch.einsum('bix,iox->box', z[:, :, :self.modes], self.weights1)
        return torch.fft.irfft(out, n=x.size(-1))


class FNOBlock1d(nn.Module):

    def __init__(self, modes, width):
        super().__init__()
        self.conv = SpectralConv1d(width, width, modes)
        self.w = nn.Conv1d(width, width, 1)

    def forward(self, x):
        return x + F.gelu(self.conv(x) + self.w(x))


class FNO1d(nn.Module):

    def __init__(
        self,
        in_channels=2,
        out_channels=1,
        embed_dim=32,
        modes=64,
        width=64,
        lift_dim=128,
        num_blocks=4,
        padding=128
    ):
        super().__init__()
        if padding < 0 or (in_channels, out_channels) != (2, 1):
            raise ValueError('Expected current/time to voltage')
        self.padding = padding
        self.fc0 = nn.Sequential(nn.Linear(in_channels, embed_dim), nn.GELU(), nn.Linear(embed_dim, width))
        self.blocks = nn.ModuleList((FNOBlock1d(modes, width) for _ in range(num_blocks)))
        self.fc1 = nn.Sequential(
            nn.Linear(width, lift_dim),
            nn.GELU(),
            nn.Linear(lift_dim, width),
            nn.GELU(),
            nn.Linear(width, out_channels)
        )

    def forward(self, x, grid=None):
        if grid is not None:
            x = torch.stack((x.squeeze(-1) if x.ndim == 3 else x, grid), dim=-1)
        n = x.shape[1]
        x = F.pad(self.fc0(x).transpose(1, 2), (0, self.padding))
        for block in self.blocks:
            x = block(x)
        return self.fc1(x[:, :, :n].transpose(1, 2)).squeeze(-1)
