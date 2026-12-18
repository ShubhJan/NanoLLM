"""Warmup and repeated measurements on one device. No attention diagnostics."""

from dataclasses import asdict
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch

from nanollm.data.prepared import load_prepared
from nanollm.inference.generation import generate
from nanollm.inference.sampling import Sampling
from nanollm.model import Transformer
from nanollm.training.checkpoint import seed_generators
from nanollm.training.records import environment, peak_process_mib
from nanollm.training.steps import (evaluate, make_optimizer, select_device, train_step,
                                    validation_batches)
from .records import positive


def timings(seconds, tokens_per_trial):
    """Nearest-rank p95. Aggregate throughput weights trials by elapsed time."""
    positive("tokens_per_trial", tokens_per_trial)
    if not seconds or any(not math.isfinite(x) or x <= 0 for x in seconds):
        raise ValueError("Need positive finite trial durations")
    return {
        "trials": len(seconds), "total_seconds": sum(seconds),
        "mean_ms": 1000 * mean(seconds), "median_ms": 1000 * median(seconds),
        "p95_ms": 1000 * sorted(seconds)[math.ceil(0.95 * len(seconds)) - 1],
        "tokens_per_second": tokens_per_trial * len(seconds) / sum(seconds),
    }


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark_training(cfg, warmup, repeats):
    """Time consecutive real AdamW updates on a disposable, seeded model."""
    positive("warmup", warmup)
    positive("repeats", repeats)
    if warmup + repeats > cfg.max_steps:
        raise ValueError("Warmup + timed updates exceed the scheduler horizon")
    device = select_device(cfg.device)
    torch.set_num_threads(cfg.cpu_threads)
    generators = seed_generators(cfg.seed)
    tokenizer, splits, report = load_prepared(Path(cfg.dataset_dir), cfg.tokenizer)
    model = Transformer(cfg.model_config(tokenizer)).to(device=device, dtype=torch.float32)
    if model.config.tie_weights:
        model.lm_head.weight = model.token_embedding.weight
    optimizer = make_optimizer(model, cfg)
    fixed = validation_batches(splits["validation"], cfg, generators["validation"])
    durations = []
    for step in range(1, warmup + repeats + 1):
        sync(device)
        start = perf_counter()
        # train_step synchronizes after the update on CUDA.
        train_step(model, optimizer, splits["train"], generators["train"], cfg, step, device)
        elapsed = perf_counter() - start
        if step > warmup:
            durations.append(elapsed)
    validation = evaluate(model, fixed, device)
    return {
        "kind": "training", "environment": environment(device, cfg),
        "config": asdict(cfg), "model_config": asdict(model.config),
        "parameter_count": model.num_parameters(), "warmup_updates": warmup,
        "dataset_sha256": report["dataset_sha256"], "tokenizer_sha256": report["tokenizer_sha256"],
        "step_seconds": durations, "timing": timings(durations, cfg.batch_size * cfg.context_length),
        "sampled_validation_loss": validation, "peak_process_mib": peak_process_mib(),
    }


def cache_bytes(config, positions, *, batch_size=1, element_bytes=4):
    """K and V per layer. Excludes recomputation intermediates and allocator overhead."""
    positive("batch_size", batch_size)
    positive("element_bytes", element_bytes)
    if type(positions) is not int or not 0 <= positions <= config.context_length:
        raise ValueError("Cache length outside the model context")
    return (2 * config.n_layers * batch_size * config.n_heads * positions
            * config.head_dim * element_bytes)


def benchmark_inference(loaded, prompt, count, warmup, repeats, seed=42, sampling=Sampling(0)):
    """Alternate order and measure both paths under the same decoding policy."""
    for name, value in (("warmup", warmup), ("repeats", repeats), ("count", count)):
        positive(name, value)
    model = loaded.model
    device = model.token_embedding.weight.device
    prompt_tokens = len(loaded.tokenizer.encode(prompt))
    peak_positions = min(prompt_tokens + count - 1, model.config.context_length)
    trials = {"cached": [], "uncached": []}
    reference = None
    identical = True
    for index in range(warmup + repeats):
        for cached in ((False, True) if index % 2 == 0 else (True, False)):
            sync(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            result = generate(model, loaded.tokenizer, prompt, max_new_tokens=count,
                              sampling=sampling, seed=seed, use_cache=cached)
            if len(result.generated_ids) != count:
                raise RuntimeError("Unexpected generation length")
            if reference is None:
                reference = result.generated_ids
            identical &= result.generated_ids == reference
            if index >= warmup:
                trials["cached" if cached else "uncached"].append({
                    "prefill_seconds": result.prefill_seconds,
                    "first_token_seconds": result.first_token_seconds,
                    "duration_seconds": result.duration_seconds,
                    "cache_rebuilds": result.cache_rebuilds,
                    "live_kv_bytes": result.peak_cache_bytes,
                    "cuda_peak_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                                  if device.type == "cuda" else None),
                })
    modes = {}
    for mode, rows in trials.items():
        estimate = cache_bytes(model.config, peak_positions) if mode == "cached" else 0
        modes[mode] = {
            "theoretical_kv_bytes": estimate, "trials": rows,
            "prefill": timings([r["prefill_seconds"] for r in rows], min(
                prompt_tokens, model.config.context_length)),
            "first_token": timings([r["first_token_seconds"] for r in rows], 1),
            "generation": timings([r["duration_seconds"] for r in rows], count),
        }
    return {"prompt": prompt, "prompt_tokens": prompt_tokens, "generated_tokens": count,
            "seed": seed, "sampling": asdict(sampling), "warmups_per_mode": warmup,
            "all_ids_match": identical, "modes": modes}
