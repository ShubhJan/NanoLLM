"""One pre-normalized decoder block with two residual paths."""

from torch import Tensor, nn

from nanollm.inference.cache import LayerCache
from .attention import CausalSelfAttention
from .config import ModelConfig
from .feedforward import FeedForward, SwiGLU
from .normalization import make_norm


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention_norm = make_norm(config)
        self.attention = CausalSelfAttention(config)
        self.mlp_norm = make_norm(config)
        self.mlp = SwiGLU(config) if config.feedforward == "swiglu" else FeedForward(config)

    def forward(
        self, x: Tensor, *, return_weights: bool = False, position_offset: int = 0,
        cache: LayerCache | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Both residual additions preserve [B,T,D]."""
        update, weights = self.attention(
            self.attention_norm(x), return_weights=return_weights, position_offset=position_offset,
            cache=cache,
        )
        x = x + update
        x = x + self.mlp(self.mlp_norm(x))
        return x, weights
