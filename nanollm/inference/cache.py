"""Request-local attention state. These tensors never belong to a module."""

from dataclasses import dataclass

import torch


@dataclass
class LayerCache:
    key: torch.Tensor | None = None    # [batch, heads, cached positions, head width]
    value: torch.Tensor | None = None

    @property
    def length(self) -> int:
        return 0 if self.key is None else self.key.size(2)

    def append(self, key, value):
        """Keep only the projected K and V. RoPE has already acted on K."""
        if self.key is None:
            # K and V can be views of the packed QKV projection. Give each
            # its own compact storage so the cache doesn't keep Q alive.
            self.key = key.detach().clone(memory_format=torch.contiguous_format)
            self.value = value.detach().clone(memory_format=torch.contiguous_format)
        else:
            for past, new in ((self.key, key), (self.value, value)):
                if (past.shape[:2] != new.shape[:2] or past.shape[3:] != new.shape[3:]
                        or past.device != new.device or past.dtype != new.dtype):
                    raise ValueError("Cache batch, heads, width, device or dtype mismatch")
            self.key = torch.cat((self.key, key.detach()), dim=2)
            self.value = torch.cat((self.value, value.detach()), dim=2)
        return self.key, self.value


class KVCache:
    """One instance per sequence batch. Supply an empty instance for prefill."""

    def __init__(self, n_layers: int):
        if type(n_layers) is not int or n_layers < 1:
            raise ValueError("A cache needs at least one layer")
        self.layers = [LayerCache() for _ in range(n_layers)]

    @property
    def length(self) -> int:
        length = self.layers[0].length
        if any(layer.length != length for layer in self.layers):
            raise ValueError("Inconsistent layer lengths. Prefill a fresh cache.")
        return length

    @property
    def nbytes(self) -> int:
        """Live K/V tensor payload, excluding temporary allocations during append."""
        return sum(t.numel() * t.element_size() for layer in self.layers
                   for t in (layer.key, layer.value) if t is not None)
