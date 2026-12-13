"""Native PyTorch parameters for the archived toy recurrence.

The author calls PyTorch operations directly on the mixer's parameters. This
container supplies the names, shapes, defaults, and initialization order used
by FLA v0.6.0 without importing the optional CUDA/Triton runtime.
"""
import math

import torch
from torch import nn


class ToyGDNParameters(nn.Module):
    def __init__(self, width, heads, key_width):
        super().__init__()
        self.num_heads = heads
        self.head_k_dim = key_width
        self.head_v_dim = 2 * width // heads
        self.conv_size = 4
        key_dim = key_width * heads
        value_dim = self.head_v_dim * heads
        self.q_proj = nn.Linear(width, key_dim, bias=False)
        self.k_proj = nn.Linear(width, key_dim, bias=False)
        self.v_proj = nn.Linear(width, value_dim, bias=False)
        self.a_proj = nn.Linear(width, heads, bias=False)
        self.b_proj = nn.Linear(width, heads, bias=False)
        decay = torch.empty(heads, dtype=torch.float32).uniform_(0, 16)
        self.A_log = nn.Parameter(decay.log())
        dt = torch.exp(torch.rand(heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        dt = dt.clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.q_conv1d = nn.Conv1d(key_dim, key_dim, 4, groups=key_dim, bias=False)
        self.k_conv1d = nn.Conv1d(key_dim, key_dim, 4, groups=key_dim, bias=False)
        self.v_conv1d = nn.Conv1d(value_dim, value_dim, 4, groups=value_dim, bias=False)
        self.g_proj = nn.Linear(width, value_dim, bias=False)
        self.o_norm = nn.RMSNorm(self.head_v_dim, eps=1e-5)
        self.o_proj = nn.Linear(value_dim, width, bias=False)
