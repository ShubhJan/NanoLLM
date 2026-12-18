"""One prompt at a time, with identical sliding context semantics on both paths."""

import codecs
from dataclasses import asdict, dataclass
from time import perf_counter

import torch

from nanollm.model import Transformer
from nanollm.tokenization import ByteBPE, CharacterTokenizer
from .cache import KVCache
from .sampling import Sampling, sample_next


@dataclass
class Generation:
    prompt: str
    prompt_ids: list[int]
    truncated_prompt_tokens: int
    continuation: str
    generated_ids: list[int]
    probabilities: list[float] | None
    matched_stop: str | None
    settings: dict
    prefill_seconds: float
    first_token_seconds: float
    duration_seconds: float
    tokens_per_second: float
    peak_cache_bytes: int
    cache_rebuilds: int


@torch.inference_mode()
def generate(model: Transformer, tokenizer: CharacterTokenizer | ByteBPE,
             prompt: str | list[int], *, max_new_tokens: int = 200,
             sampling: Sampling = Sampling(), seed: int = 42, use_cache: bool = False,
             stop_strings: tuple[str, ...] = (), diagnostics: bool = False) -> Generation:
    """Generate from text or complete, decodable prompt IDs. Keep the stop token."""
    if model.training:
        raise ValueError("Call model.eval() before generating")
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("Tokenizer vocabulary size differs from the model")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if (not isinstance(sampling, Sampling) or type(use_cache) is not bool
            or type(diagnostics) is not bool):
        raise ValueError("Expected Sampling settings and boolean flags")
    if (not isinstance(stop_strings, (tuple, list))
            or any(not isinstance(s, str) or not s for s in stop_strings)):
        raise ValueError("Provide a sequence of nonempty stop strings")
    if isinstance(prompt, list):
        prompt_ids = prompt.copy()
        prompt = tokenizer.decode(prompt_ids)
    else:
        prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("Prompt must contain at least one token")

    device = model.token_embedding.weight.device
    generator = torch.Generator(device=device).manual_seed(seed)
    limit = model.config.context_length
    window = prompt_ids[-limit:]
    cache = KVCache(model.config.n_layers) if use_cache else None
    generated, probs = [], [] if diagnostics else None
    rebuilds = 0
    prefill = 0.0
    first_token = 0.0
    matched = None
    is_bpe = isinstance(tokenizer, ByteBPE)
    # Never treat an unfinished multi-byte code point as a replacement character
    # during stop detection. Decode the full continuation once for the result.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace") if is_bpe else None
    suffix = ""
    longest = max(map(len, stop_strings), default=0)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    for index in range(max_new_tokens):
        if cache is not None and cache.length == limit:
            # Retained hidden states still depend on the evicted token. Recompute
            # the complete suffix at positions 0..limit-1, even for rotary models.
            cache = KVCache(model.config.n_layers)
            rebuilds += 1
        inputs = window[-1:] if cache is not None and cache.length else window
        x = torch.tensor([inputs], dtype=torch.long, device=device)
        output = model(x) if cache is None else model.forward_cached(x, cache)
        if index == 0:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            prefill = perf_counter() - start

        token, probability = sample_next(output.logits[0, -1], sampling, generator=generator)
        if index == 0:
            # The sampled ID is now a Python integer, including on CUDA.
            first_token = perf_counter() - start
        generated.append(token)
        if diagnostics:
            probs.append(probability)
        window.append(token)
        if len(window) > limit:
            window.pop(0)

        if stop_strings:
            if is_bpe:
                suffix += decoder.decode(tokenizer.vocab[token], final=index + 1 == max_new_tokens)
            else:
                suffix += tokenizer.characters[token]
            matched = next((s for s in stop_strings if s in suffix), None)
            if matched is not None:
                break
            suffix = suffix[-longest:]

    duration = perf_counter() - start
    continuation = (tokenizer.decode(generated, errors="replace") if is_bpe
                    else tokenizer.decode(generated))
    settings = dict(max_new_tokens=max_new_tokens, seed=seed, use_cache=use_cache,
                    stop_strings=list(stop_strings), diagnostics=diagnostics,
                    device=str(device), **asdict(sampling))
    # The live cache grows monotonically and stays at capacity on every rebuild.
    return Generation(
        prompt, prompt_ids, max(0, len(prompt_ids) - limit), continuation,
        generated, probs, matched, settings, prefill, first_token, duration,
        len(generated) / duration if duration else 0.0,
        cache.nbytes if cache is not None else 0, rebuilds,
    )
