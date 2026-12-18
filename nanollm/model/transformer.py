"""One decoder stack with independently configurable positions, norms and MLPs."""

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from nanollm.inference.cache import KVCache
from .block import DecoderBlock
from .config import ModelConfig
from .normalization import make_norm


@dataclass
class ModelOutput:
    logits: torch.Tensor  # [batch, time, vocabulary]
    loss: torch.Tensor | None  # Mean over batch and time, if targets were supplied.
    attentions: tuple[torch.Tensor, ...] | None  # One [B,H,T,S+T] snapshot per block.


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.position_embedding = (
            nn.Embedding(config.context_length, config.d_model)
            if config.position_encoding == "learned" else None
        )
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(DecoderBlock(config) for _ in range(config.n_layers))
        self.final_norm = make_norm(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self._initialize()
        if config.tie_weights:
            self.lm_head.weight = self.token_embedding.weight

    def _initialize(self) -> None:
        """Seed torch before construction. Scale the two residual updates per layer."""
        residual_outputs = {
            projection for block in self.blocks
            for projection in (block.attention.out_proj, block.mlp.out_proj)
        }
        residual_std = 0.02 / math.sqrt(2 * self.config.n_layers)
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                std = residual_std if module in residual_outputs else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Both normalizers start with unit scale. Only LayerNorm can have a bias.

    def num_parameters(self) -> int:
        """parameters() visits a shared trainable parameter only once."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _validate_ids(self, ids: torch.Tensor, name: str) -> None:
        if not isinstance(ids, torch.Tensor) or ids.dtype != torch.long:
            raise TypeError(f"{name} must be a torch.long tensor")
        if ids.ndim != 2 or ids.numel() == 0:
            raise ValueError(f"{name} must have nonempty shape [batch, time]")
        if ids.size(1) > self.config.context_length:
            raise ValueError(f"{name} exceeds context_length")
        if ids.device != self.token_embedding.weight.device:
            raise ValueError(f"{name} and model must be on the same device")
        if ids.min() < 0 or ids.max() >= self.config.vocab_size:
            raise ValueError(f"{name} contains an ID outside the vocabulary")

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None, *,
        return_attentions: bool = False, position_offset: int = 0,
    ) -> ModelOutput:
        """Consume [B,T] IDs and optional already-shifted [B,T] next-token labels."""
        return self._forward(input_ids, targets, return_attentions, position_offset, None)

    @torch.inference_mode()
    def forward_cached(
        self, input_ids: torch.Tensor, cache: KVCache, *, return_attentions: bool = False,
    ) -> ModelOutput:
        """Append [B,T] new IDs in place and return only their logits. Prefill at S=0."""
        if self.training:
            raise ValueError("Cached inference requires model.eval()")
        if not isinstance(cache, KVCache) or len(cache.layers) != len(self.blocks):
            raise ValueError("Provide one cache per decoder layer")
        return self._forward(input_ids, None, return_attentions, cache.length, cache)

    def _forward(self, input_ids, targets, return_attentions, position_offset, cache):
        self._validate_ids(input_ids, "input_ids")
        if targets is not None:
            self._validate_ids(targets, "targets")
            if targets.shape != input_ids.shape:
                raise ValueError("targets must have the same shape as input_ids")

        if type(position_offset) is not int or position_offset < 0:
            raise ValueError("position_offset must be a nonnegative integer")
        stop = position_offset + input_ids.size(1)
        if stop > self.config.context_length:
            raise ValueError("Positions exceed context_length")
        combined = self.token_embedding(input_ids)
        if self.position_embedding is not None:
            positions = torch.arange(position_offset, stop, device=input_ids.device)
            combined = combined + self.position_embedding(positions)
        x = self.embedding_dropout(combined)
        snapshots = [] if return_attentions else None
        for index, block in enumerate(self.blocks):
            x, weights = block(x, return_weights=return_attentions, position_offset=position_offset,
                               cache=cache.layers[index] if cache is not None else None)
            if snapshots is not None:
                snapshots.append(weights)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            # Phase 1 supplies Y[t] = token[t+1]. Preserve all B*T predictions.
            loss = F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1))
        return ModelOutput(logits, loss, tuple(snapshots) if snapshots is not None else None)
