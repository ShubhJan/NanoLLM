"""Explicit multi-head causal self-attention over a batch of token vectors."""

import math

import torch
from torch import nn

from nanollm.inference.cache import LayerCache
from .config import ModelConfig
from .rope import RotaryEmbedding


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.head_dim
        width = config.d_model
        # Stack three independent projections into a single linear operation.
        self.qkv = nn.Linear(width, 3 * width, bias=config.bias)
        self.out_proj = nn.Linear(width, width, bias=config.bias)
        self.attention_dropout = nn.Dropout(config.dropout)
        self.output_dropout = nn.Dropout(config.dropout)
        length = config.context_length
        self.rope = (
            RotaryEmbedding(self.head_dim, length, config.rope_theta)
            if config.position_encoding == "rope" else None
        )
        # Rows are queries, columns are keys. Rebuild from config on load.
        self.register_buffer(
            "causal_mask", torch.ones(length, length, dtype=torch.bool).tril(),
            persistent=False,
        )

    def project_heads(
        self, x: torch.Tensor, *, position_offset: int = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project [B,T,D] to [B,H,T,Dh] and optionally rotate queries and keys."""
        batch, time, _ = x.shape
        projected = self.qkv(x).view(batch, time, 3, self.n_heads, self.head_dim)
        q, k, v = projected.transpose(1, 3).unbind(dim=2)
        if self.rope is not None:
            q = self.rope(q, offset=position_offset)
            k = self.rope(k, offset=position_offset)
        return q, k, v

    def forward(
        self, x: torch.Tensor, *, return_weights: bool = False, position_offset: int = 0,
        cache: LayerCache | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return [B,T,D] and optional [B,H,T,S+T] weights for S past positions."""
        batch, time, width = x.shape
        past = 0 if cache is None else cache.length
        if not 1 <= time <= self.causal_mask.size(0) - past:
            raise ValueError("Attention length outside configured context")
        if cache is not None and (self.training or position_offset != past):
            raise ValueError("Cached attention needs eval mode and offset equal to cache length")
        q, k, v = self.project_heads(x, position_offset=position_offset)
        if cache is not None:
            k, v = cache.append(k, v)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # New query i can attend through key past+i, including its own key.
        allowed = self.causal_mask[past:past + time, :past + time]
        weights = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
        values = self.attention_dropout(weights) @ v  # [B,H,T,Dh]
        joined = values.transpose(1, 2).contiguous().view(batch, time, width)
        output = self.output_dropout(self.out_proj(joined))
        return output, weights.detach().clone() if return_weights else None
