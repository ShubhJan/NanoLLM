"""Validated dimensions and independently selectable decoder components."""

from dataclasses import dataclass
import math
from pathlib import Path
import tomllib

from nanollm.tokenization import ByteBPE, CharacterTokenizer

# The wheel places the checkout's configs/ inside the package namespace.
_PACKAGE = Path(__file__).resolve().parents[1]
_CONFIGS = _PACKAGE / "configs"
if not _CONFIGS.is_dir():
    _CONFIGS = _PACKAGE.parent / "configs"
PRESETS = _CONFIGS / "presets.toml"
VARIANTS = {
    "baseline": dict(position_encoding="learned", normalization="layernorm", feedforward="gelu"),
    "modern": dict(position_encoding="rope", normalization="rmsnorm", feedforward="swiglu"),
}


def validate_positive(name: str, value: float) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    context_length: int
    ffn_hidden_dim: int
    dropout: float = 0.0
    bias: bool = True
    tie_weights: bool = True
    position_encoding: str = "learned"
    normalization: str = "layernorm"
    feedforward: str = "gelu"
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self):
        for name in ("vocab_size", "d_model", "n_layers", "n_heads",
                     "context_length", "ffn_hidden_dim"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if type(self.dropout) not in (int, float) or not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        if type(self.bias) is not bool or type(self.tie_weights) is not bool:
            raise ValueError("bias and tie_weights must be booleans")
        for name in ("position_encoding", "normalization", "feedforward"):
            choices = (VARIANTS["baseline"][name], VARIANTS["modern"][name])
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}")
        validate_positive("rope_theta", self.rope_theta)
        validate_positive("norm_eps", self.norm_eps)
        if self.position_encoding == "rope" and self.head_dim % 2:
            raise ValueError("RoPE requires an even head dimension")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_preset(
        cls, name: str, tokenizer: CharacterTokenizer | ByteBPE, *,
        dropout: float = 0.0, bias: bool = True, tie_weights: bool = True,
        path: Path = PRESETS, variant: str = "baseline", **overrides,
    ) -> "ModelConfig":
        """Resolve the variant first, then apply per-component overrides."""
        with path.open("rb") as source:
            presets = tomllib.load(source)
        if name not in presets:
            raise ValueError(f"Unknown preset {name!r}. Choose from {', '.join(presets)}")
        if not isinstance(variant, str) or variant not in VARIANTS:
            raise ValueError(f"Unknown variant {variant!r}. Choose from {', '.join(VARIANTS)}")
        components = VARIANTS[variant] | overrides
        return cls(**presets[name], vocab_size=tokenizer.vocab_size, dropout=dropout,
                   bias=bias, tie_weights=tie_weights, **components)
