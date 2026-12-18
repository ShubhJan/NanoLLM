"""Feature-wise normalization shared by the two branches and output layer."""

import torch
from torch import nn

from .config import ModelConfig, validate_positive


class RMSNorm(nn.Module):
    """Scale each vector along its last axis without centering or an offset."""

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        validate_positive("eps", eps)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 0 or x.size(-1) != self.weight.numel() or not x.is_floating_point():
            raise ValueError("Expected floating-point vectors of the configured width")
        # Square and reduce in at least float32 to avoid fp16 overflow.
        values = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        inv_rms = torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + self.eps)
        return (values * inv_rms * self.weight).to(x.dtype)


def make_norm(config: ModelConfig) -> nn.Module:
    if config.normalization == "rmsnorm":
        return RMSNorm(config.d_model, config.norm_eps)
    return nn.LayerNorm(config.d_model, eps=config.norm_eps, bias=config.bias)
