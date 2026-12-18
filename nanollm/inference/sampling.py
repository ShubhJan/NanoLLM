"""Select one next token from a single vocabulary vector, without modifying logits."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class Sampling:
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float = 1.0

    def __post_init__(self):
        t = self.temperature
        if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if self.top_k is not None and (type(self.top_k) is not int or self.top_k <= 0):
            raise ValueError("top_k must be a positive integer or None")
        if type(self.top_p) not in (int, float) or not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")


def _check_logits(logits):
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 1 or not logits.numel()
            or not logits.is_floating_point() or not torch.isfinite(logits).all()):
        raise ValueError("Expected a nonempty vector of finite floating-point logits")


@torch.inference_mode()
def probabilities(logits: torch.Tensor, settings: Sampling) -> torch.Tensor:
    """Apply temperature, then top-k, then top-p on the renormalized k candidates."""
    _check_logits(logits)
    if settings.temperature == 0:
        result = torch.zeros_like(logits, dtype=torch.float64)
        result[logits.argmax()] = 1
        return result

    # Center before division so even extremely small temperatures retain a finite max.
    scores = logits.double()
    if settings.temperature < 1:
        scores = scores - scores.max()
    scaled = scores / settings.temperature
    if settings.top_k is None and settings.top_p == 1:
        return scaled.softmax(dim=0)
    # Stable sort breaks ties by ascending ID. Slicing saturates at vocabulary size.
    order = scaled.argsort(descending=True, stable=True)[:settings.top_k]
    probs = scaled[order].softmax(dim=0)
    if settings.top_p < 1:
        # Drop a token only if the mass strictly BEFORE it already reached p.
        remove = probs.cumsum(dim=0)[:-1] >= settings.top_p
        probs[1:] = probs[1:].masked_fill(remove, 0)
        probs = probs / probs.sum()
    return torch.zeros_like(scores).scatter(0, order, probs)


def sample_next(logits: torch.Tensor, settings: Sampling, *,
                generator: torch.Generator) -> tuple[int, float]:
    """Return the chosen ID and its probability under the final sampling policy."""
    if (not isinstance(generator, torch.Generator) or not isinstance(logits, torch.Tensor)
            or generator.device != logits.device):
        raise ValueError("Use a torch.Generator on the logits device")
    if settings.temperature == 0:
        _check_logits(logits)
        return logits.argmax().item(), 1.0
    probs = probabilities(logits, settings)
    token = torch.multinomial(probs, 1, generator=generator).item()
    return token, probs[token].item()
