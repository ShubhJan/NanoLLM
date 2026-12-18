"""Resolve the TOML experiment and validate it before allocating a decoder."""

from dataclasses import dataclass, replace
import math
import tomllib

from nanollm.data.prepared import TOKENIZERS
from nanollm.model.config import ModelConfig, PRESETS, VARIANTS

TRAINING_PRESETS = PRESETS.with_name("training.toml")
RESUME_OVERRIDES = {"device", "cpu_threads", "dataset_dir", "wall_time_seconds"}


@dataclass(frozen=True, slots=True)
class TrainingConfig:
    model: str
    architecture: str
    tokenizer: str
    dataset_dir: str
    output_dir: str
    batch_size: int
    context_length: int
    max_steps: int
    learning_rate: float
    min_learning_rate: float
    warmup_steps: int
    weight_decay: float
    beta1: float
    beta2: float
    gradient_clip: float
    dropout: float
    eval_interval: int
    eval_batches: int
    checkpoint_interval: int
    log_interval: int
    seed: int
    device: str
    cpu_threads: int
    wall_time_seconds: float | None = None
    ffn_hidden_dim: int | None = None

    def model_config(self, tokenizer) -> ModelConfig:
        """Resolve a preset and optionally vary only its intermediate MLP width."""
        config = ModelConfig.from_preset(self.model, tokenizer, variant=self.architecture,
                                         dropout=self.dropout)
        if self.ffn_hidden_dim is not None:
            config = replace(config, ffn_hidden_dim=self.ffn_hidden_dim)
        return config

    @classmethod
    def from_preset(cls, name="local_debug", **overrides):
        with TRAINING_PRESETS.open("rb") as source:
            presets = tomllib.load(source)
        defaults = presets.pop("defaults")
        if name not in presets:
            raise ValueError(f"Unknown training preset {name!r}")
        return cls(**(defaults | presets[name] | overrides))

    def __post_init__(self):
        with PRESETS.open("rb") as source:
            models = tomllib.load(source)
        for name, choices in (("model", models), ("architecture", VARIANTS),
                              ("tokenizer", TOKENIZERS), ("device", ("auto", "cpu", "cuda"))):
            value = getattr(self, name)
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{name} must be one of {tuple(choices)}")
        for name in ("dataset_dir", "output_dir"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or "\x00" in value:
                raise ValueError(f"Invalid {name}")
        for name in ("batch_size", "context_length", "max_steps", "eval_interval",
                     "eval_batches", "checkpoint_interval", "log_interval", "cpu_threads"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.context_length > models[self.model]["context_length"]:
            raise ValueError("context_length exceeds the model preset")
        if self.ffn_hidden_dim is not None and (
            type(self.ffn_hidden_dim) is not int or self.ffn_hidden_dim < 1
        ):
            raise ValueError("ffn_hidden_dim must be a positive integer or None")
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2**63)")
        if type(self.warmup_steps) is not int or not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("warmup_steps must be in [0, max_steps)")
        for name in ("learning_rate", "min_learning_rate", "weight_decay", "beta1", "beta2",
                     "gradient_clip", "dropout", "wall_time_seconds"):
            value = getattr(self, name)
            if name == "wall_time_seconds" and value is None:
                continue
            if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not self.learning_rate or self.min_learning_rate > self.learning_rate:
            raise ValueError("Require positive learning_rate >= min_learning_rate")
        if max(self.dropout, self.beta1, self.beta2) >= 1:
            raise ValueError("dropout and AdamW betas must be below 1")
        if not self.gradient_clip or self.wall_time_seconds == 0:
            raise ValueError("gradient_clip and optional wall_time_seconds must be positive")
