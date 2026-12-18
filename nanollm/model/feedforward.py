"""A shared MLP transforms the final axis of each [B,T,D] token independently."""

from torch import Tensor, nn

from .config import ModelConfig


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        width, hidden = config.d_model, config.ffn_hidden_dim
        self.in_proj = nn.Linear(width, hidden, bias=config.bias)
        self.activation = nn.GELU()
        self.out_proj = nn.Linear(hidden, width, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.activation(self.in_proj(x))  # [B,T,ffn_hidden_dim]
        return self.dropout(self.out_proj(hidden))


class SwiGLU(nn.Module):
    """Two independent D → F projections, an elementwise gate and F → D output."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        width, hidden = config.d_model, config.ffn_hidden_dim
        self.gate_proj = nn.Linear(width, hidden, bias=config.bias)
        self.up_proj = nn.Linear(width, hidden, bias=config.bias)
        self.activation = nn.SiLU()
        self.out_proj = nn.Linear(hidden, width, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor) -> Tensor:
        gate = self.activation(self.gate_proj(x))
        hidden = gate * self.up_proj(x)  # [B,T,F]
        return self.dropout(self.out_proj(hidden))
