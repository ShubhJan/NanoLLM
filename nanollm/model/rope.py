"""Rotary positions for adjacent even/odd coordinates in each attention head."""

import torch
from torch import nn

from .config import validate_positive


class RotaryEmbedding(nn.Module):
    """Rotate one [B,H,T,Dh] tensor at contiguous positions starting at offset."""

    def __init__(self, head_dim: int, context_length: int, theta: float = 10000.0):
        super().__init__()
        if type(head_dim) is not int or head_dim <= 0 or head_dim % 2:
            raise ValueError("RoPE requires a positive even head dimension")
        if type(context_length) is not int or context_length < 1:
            raise ValueError("Expected a positive context length")
        validate_positive("theta", theta)
        self.head_dim = head_dim
        # Precompute once. These tables follow device moves and can be rebuilt
        # from the configuration, so they do not belong in the state dictionary.
        pairs = torch.arange(0, head_dim, 2, dtype=torch.float64)
        inv_freq = theta ** (-pairs / head_dim)
        positions = torch.arange(context_length, dtype=torch.float64)
        angles = positions[:, None] * inv_freq[None, :]
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, *, offset: int = 0) -> torch.Tensor:
        if x.ndim != 4 or x.size(-1) != self.head_dim or not x.is_floating_point():
            raise ValueError("Expected floating-point [B,H,T,Dh] with the configured Dh")
        time = x.size(-2)
        if type(offset) is not int or offset < 0 or time < 1 or offset + time > self.cos.size(0):
            raise ValueError("RoPE positions outside configured context")
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        # [T,Dh/2] broadcasts across batch and heads.
        cos = self.cos[offset:offset + time].to(values.dtype)
        sin = self.sin[offset:offset + time].to(values.dtype)
        even, odd = values[..., 0::2], values[..., 1::2]
        rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
        return rotated.flatten(-2).to(x.dtype)
