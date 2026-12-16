"""Sample windows from exactly one CPU split at a time."""

import torch


def batch(tokens: torch.Tensor, batch_size: int, context_length: int, *,
          generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Return [batch, time] input and next-token target matrices."""
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 1:
        raise ValueError("Expected a one-dimensional token tensor")
    if tokens.dtype != torch.long or tokens.device.type != "cpu":
        raise ValueError("Expected CPU torch.long tokens")
    if not isinstance(generator, torch.Generator):
        raise TypeError("Provide an independent generator for each split")
    for value in (batch_size, context_length):
        if type(value) is not int or value < 1:
            raise ValueError("Batch size and context length must be positive integers")
    count = len(tokens) - context_length
    if count < 1:
        raise ValueError("Need at least context_length + 1 tokens")
    starts = torch.randint(count, (batch_size,), generator=generator)
    # unfold is a view of all N-T windows. Only the sampled rows are copied.
    windows = tokens.unfold(0, context_length + 1, 1)[starts]
    return windows[:, :-1].contiguous(), windows[:, 1:].contiguous()
