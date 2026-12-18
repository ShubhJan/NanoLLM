"""Teacher-forced evaluation of a contiguous suffix of a held-out ID stream."""

from hashlib import sha256
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from nanollm.tokenization import ByteBPE
from nanollm.training.steps import perplexity
from .records import positive


def byte_table(tokenizer):
    """One exact byte string per ID, including incomplete UTF-8 fragments."""
    if isinstance(tokenizer, ByteBPE):
        return tokenizer.vocab
    return [char.encode("utf-8") for char in tokenizer.characters]


def coverage(tokens, tokenizer, start_byte=None):
    """Find a token-aligned byte boundary and hash the exact scored suffix."""
    table = byte_table(tokenizer)
    ids = tokens.tolist()
    if start_byte is None:
        start_byte = len(table[ids[0]])
    positive("start_byte", start_byte)
    offset = 0
    for i, token in enumerate(ids):
        if offset == start_byte:
            scored = b"".join(table[t] for t in ids[i:])
            return {"first_target": i, "excluded_bytes": offset, "scored_bytes": len(scored),
                    "stream_bytes": offset + len(scored), "scored_sha256": sha256(scored).hexdigest()}
        offset += len(table[token])
        if offset > start_byte:
            break
    raise ValueError("start_byte must be a token boundary with at least one remaining target")


def target_windows(length, context, stride, first_target=1):
    """Yield (input_start, target_start, target_end) with half-open target intervals."""
    for name, value in (("length", length), ("context", context), ("stride", stride),
                        ("first_target", first_target)):
        positive(name, value)
    if stride > context or first_target >= length:
        raise ValueError("Need stride <= context and at least one reachable target")
    lo = first_target
    end = min(length, context + 1)
    while lo < length:
        if end > lo:
            # End-exclusive input slice [start, end-1) predicts [start+1, end).
            yield max(0, end - 1 - context), lo, end
            lo = end
        end = min(length, end + stride)


def score_metrics(nll, targets, byte_count):
    positive("targets", targets)
    positive("byte_count", byte_count)
    if not math.isfinite(nll) or nll < 0:
        raise ValueError("Total negative log likelihood must be finite and nonnegative")
    loss = nll / targets
    ppl = perplexity(loss)
    return {"total_nll_nats": nll, "evaluated_tokens": targets, "mean_cross_entropy": loss,
            "perplexity": ppl if math.isfinite(ppl) else "inf",
            "bits_per_byte": nll / (math.log(2) * byte_count)}


@torch.inference_mode()
def evaluate_stream(model, tokens, tokenizer, *, batch_size=16, stride=None, start_byte=None):
    """Score each selected validation target once, with no training-split context."""
    positive("batch_size", batch_size)
    if (not isinstance(tokens, torch.Tensor) or tokens.ndim != 1 or tokens.numel() < 2
            or tokens.dtype != torch.long or tokens.device.type != "cpu"
            or tokens.min() < 0 or tokens.max() >= tokenizer.vocab_size):
        raise ValueError("Expected at least two valid CPU long token IDs")
    if model.config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Model and tokenizer vocabularies differ")
    context = model.config.context_length
    stride = max(1, context // 2) if stride is None else stride
    device = model.token_embedding.weight.device
    info = coverage(tokens, tokenizer, start_byte)
    windows = list(target_windows(len(tokens), context, stride, info["first_target"]))
    previous = model.training
    model.eval()
    try:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = perf_counter()
        count, nll = 0, 0.0
        for index in range(0, len(windows), batch_size):
            rows = windows[index:index + batch_size]
            # All rows have width C unless the entire stream is shorter.
            x = torch.stack([tokens[a:b-1] for a, _, b in rows])
            y = torch.stack([tokens[a+1:b] for a, _, b in rows])
            for labels, (a, lo, _) in zip(y, rows):
                labels[:lo - a - 1] = -100  # Context already scored or deliberately excluded.
            count += int((y != -100).sum())
            logits = model(x.to(device)).logits
            losses = F.cross_entropy(logits.flatten(0, 1), y.to(device).flatten(),
                                     ignore_index=-100, reduction="none")
            nll += losses.double().sum().item()
        elapsed = perf_counter() - start
    finally:
        model.train(previous)
    if count != len(tokens) - info["first_target"]:
        raise RuntimeError("Incorrect validation coverage")
    return {**info, **score_metrics(nll, count, info["scored_bytes"]),
            "stream_tokens": len(tokens), "windows": len(windows), "context": context,
            "stride": stride, "batch_size": batch_size, "duration_seconds": elapsed,
            "tokens_per_second": count / elapsed}
