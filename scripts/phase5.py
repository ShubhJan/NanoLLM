"""Reproduce the nine Phase 5 samples and a small, fixed CPU timing check."""

import argparse
from dataclasses import asdict
from pathlib import Path
import platform
from statistics import median

import torch

from nanollm.data.corpus import write_json
from nanollm.inference.cache import KVCache
from nanollm.inference.generation import generate
from nanollm.inference.loader import load_inference
from nanollm.inference.prompts import PROMPTS
from nanollm.inference.sampling import Sampling
from nanollm.training.records import source_status

CHECKPOINT = Path("checkpoints/phase4-local-debug/best.pt")
OUTPUT = Path("results/phase5")
SETTINGS = {"A": Sampling(0), "B": Sampling(0.8, top_k=20), "C": Sampling(1, top_p=0.9)}
TRIALS = 5


@torch.inference_mode()
def compare_logits(model, ids):
    """Compare the next-token scores through the first shift using the same real IDs."""
    limit = model.config.context_length
    cache = KVCache(model.config.n_layers)
    worst = 0.0
    for end in range(1, limit + 2):
        x = torch.tensor([ids[max(0, end - limit):end]])
        expected = model(x).logits[0, -1]
        if cache.length == limit:
            cache = KVCache(model.config.n_layers)
        actual = model.forward_cached(x if not cache.length else x[:, -1:], cache).logits[0, -1]
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        worst = max(worst, (actual - expected).abs().max().item())
    return worst


def measure(loaded, prompt, count, expected_ids):
    trials = {"uncached": [], "cached": []}
    # One unmeasured warmup per mode. Alternate which mode goes first.
    for i in range(TRIALS + 1):
        for cached in ((True, False) if i % 2 else (False, True)):
            result = generate(loaded.model, loaded.tokenizer, prompt, sampling=SETTINGS["A"],
                              max_new_tokens=count, use_cache=cached, seed=42)
            if result.generated_ids != expected_ids[:count] or len(result.generated_ids) != count:
                raise AssertionError(f"Greedy output mismatch for {prompt!r} at {count} tokens")
            if i:
                trials["cached" if cached else "uncached"].append({
                    "prefill_ms": result.prefill_seconds * 1000,
                    "duration_ms": result.duration_seconds * 1000,
                    "tokens_per_second": result.tokens_per_second,
                    "peak_cache_bytes": result.peak_cache_bytes,
                    "cache_rebuilds": result.cache_rebuilds,
                })
    medians = {mode: {key: median(r[key] for r in runs) for key in runs[0]}
               for mode, runs in trials.items()}
    return {"prompt": prompt, "prompt_tokens": len(result.prompt_ids),
            "generated_tokens": len(result.generated_ids), "all_ids_match": True,
            "median": medians, "trials": trials}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    if any((args.output_dir / name).exists() for name in ("generations.json", "measurements.json")):
        parser.error("Results already exist. Choose a fresh --output-dir.")
    torch.set_num_threads(1)
    try:
        loaded = load_inference(args.checkpoint)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    info = {"model": loaded.identity, "device": "cpu", "cpu_threads": torch.get_num_threads(),
            "python": platform.python_version(), "pytorch": str(torch.__version__),
            "processor": platform.processor(), "platform": platform.platform(),
            "git": source_status()}
    samples, checks = [], []
    for prompt in PROMPTS["tinyshakespeare"]:
        for name, sampling in SETTINGS.items():
            result = generate(loaded.model, loaded.tokenizer, prompt, use_cache=True,
                              sampling=sampling, max_new_tokens=200, seed=42)
            samples.append({"experiment": name, **asdict(result)})
            print(name, repr(prompt), len(result.generated_ids), "tokens", flush=True)
    write_json(args.output_dir / "generations.json", {**info, "samples": samples})

    errors = {}
    for greedy in (s for s in samples if s["experiment"] == "A"):
        prompt = greedy["prompt"]
        errors[prompt] = compare_logits(loaded.model, greedy["prompt_ids"] + greedy["generated_ids"])
        for count in (48, 200):
            check = measure(loaded, prompt, count, greedy["generated_ids"])
            checks.append(check)
            print(repr(prompt), count, check["median"], flush=True)
    write_json(args.output_dir / "measurements.json", {
        **info, "settings": asdict(SETTINGS["A"]), "seed": 42, "warmups_per_mode": 1,
        "trials_per_mode": TRIALS, "max_absolute_logit_error_through_first_shift": errors,
        "checks": checks,
    })


if __name__ == "__main__":
    main()
