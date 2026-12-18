"""Controlled Debug configurations and accounting for training data exposure."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from nanollm.data.batches import batch
from nanollm.data.corpus import load_corpus, split_text
from nanollm.data.prepared import load_prepared
from nanollm.training.checkpoint import load_checkpoint
from nanollm.training.config import TrainingConfig
from nanollm.training.steps import validation_batches
from .records import positive
from .validation import byte_table


def debug_plan(steps=1000, seed=42, threads=4, matched=False, bpe=False):
    """Only the named treatment changes between each pair of Debug runs."""
    positive("steps", steps)
    modern = TrainingConfig.from_preset("local_debug", seed=seed, cpu_threads=threads,
                                        max_steps=steps, warmup_steps=min(30, steps - 1))
    runs = {"baseline": replace(modern, architecture="baseline"), "modern": modern}
    if matched:
        runs["matched"] = replace(modern, ffn_hidden_dim=96)
    if bpe:
        runs["debug-bpe"] = replace(modern, tokenizer="bpe")
    return runs


def training_exposure(tokens, tokenizer, cfg, steps):
    """Replay CPU sampling exactly. Count target bytes with multiplicity, excluding X."""
    sizes = torch.tensor([len(raw) for raw in byte_table(tokenizer)])
    generator = torch.Generator().manual_seed(cfg.seed)
    total = 0
    for _ in range(steps):
        _, y = batch(tokens, cfg.batch_size, cfg.context_length, generator=generator)
        total += sizes[y].sum().item()
    return total, generator.get_state()


def validation_digest(tokens, cfg):
    """Fingerprint all repeated sampled X and Y validation windows in row order."""
    gen = torch.Generator().manual_seed(cfg.seed + 1)
    digest = hashlib.sha256()
    for x, y in validation_batches(tokens, cfg, gen):
        digest.update(json.dumps([x.tolist(), y.tolist()], separators=(",", ":")).encode())
    return digest.hexdigest()


def tokenizer_stats(root: Path, kind: str, repeats=3):
    """Time just encoding of the same raw train and validation splits without refitting."""
    positive("repeats", repeats)
    tokenizer, streams, report = load_prepared(root, kind)
    texts = split_text(load_corpus(root))
    table = byte_table(tokenizer)
    stats = {}
    for name, text in texts.items():
        expected = streams[name].tolist()
        if tokenizer.encode(text) != expected:
            raise ValueError("Warmup encoding differs from saved stream")
        seconds = []
        for _ in range(repeats):
            start = perf_counter()
            ids = tokenizer.encode(text)
            seconds.append(perf_counter() - start)
            if ids != expected:
                raise ValueError("Timed encoding differs from saved stream")
        count = len(expected)
        raw = len(text.encode("utf-8"))
        # Average over every possible complete 64-ID window in this split.
        lengths = torch.tensor([len(table[i]) for i in expected])
        prefix = torch.cat((torch.zeros(1, dtype=torch.long), lengths.cumsum(0)))
        windows = prefix[64:] - prefix[:-64]
        stats[name] = {
            "tokens": count, "bytes": raw, "tokens_per_byte": count / raw,
            "bytes_per_token": raw / count, "encode_seconds": seconds,
            "median_encode_seconds": median(seconds),
            "mean_bytes_in_64_tokens": windows.double().mean().item(),
        }
    return {"vocab_size": tokenizer.vocab_size, "tokenizer_sha256": report["tokenizer_sha256"],
            "dataset_sha256": report["dataset_sha256"], "splits": stats}


def run_accounting(run_id):
    """Verify training provenance against the actual latest checkpoint and prepared streams."""
    directory = Path("results/runs") / run_id
    summary = json.loads((directory / "summary.json").read_bytes())
    state = load_checkpoint(Path("checkpoints") / run_id / "latest.pt")
    cfg = TrainingConfig(**state["training_config"])
    tokenizer, splits, data = load_prepared(Path(cfg.dataset_dir), cfg.tokenizer)
    if (state["run_id"] != run_id or state["completed_steps"] != summary["completed_steps"]
            or state["dataset_sha256"] != data["dataset_sha256"]
            or state["tokenizer_sha256"] != data["tokenizer_sha256"]
            or state["split_sha256"] != {k: v["sha256"] for k, v in data["splits"].items()}):
        raise ValueError("Incompatible training metadata")
    total, rng = training_exposure(splits["train"], tokenizer, cfg, summary["completed_steps"])
    if not torch.equal(rng, state["rng"]["train"]):
        raise ValueError("Replay ended at a different batch RNG state")
    model_cfg = state["model_config"]
    table_size = model_cfg["vocab_size"] * model_cfg["d_model"]
    return {
        "config": asdict(cfg), "model_config": model_cfg, "summary": summary,
        "train_target_bytes_with_repeats": total, "dataset_sha256": data["dataset_sha256"],
        "tokenizer_sha256": data["tokenizer_sha256"],
        "sampled_validation_sha256": validation_digest(splits["validation"], cfg),
        "embedding_parameters": table_size, "output_matrix_entries": table_size,
        "additional_output_parameters": 0 if model_cfg["tie_weights"] else table_size,
        "segments": [{k: v for k, v in s.items() if k != "training_config"}
                     for s in state["segments"]],
    }
