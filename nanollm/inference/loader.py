"""Common strict reconstruction for training checkpoints and portable inference bundles."""

from dataclasses import asdict, dataclass
from hashlib import file_digest
from pathlib import Path

import torch

from nanollm.data.corpus import digest
from nanollm.data.prepared import TOKENIZERS
from nanollm.model import ModelConfig, Transformer
from nanollm.model.config import VARIANTS
from nanollm.tokenization import ByteBPE, CharacterTokenizer
from nanollm.training.checkpoint import load_checkpoint
from nanollm.training.steps import select_device


@dataclass
class InferenceModel:
    model: Transformer
    tokenizer: CharacterTokenizer | ByteBPE
    identity: dict


def load_inference(checkpoint, tokenizer_path=None, *, device="cpu", dataset_dir=None) -> InferenceModel:
    """Load restricted state on CPU first. No optimizer, corpus or token streams needed."""
    target = select_device(device)
    path = Path(checkpoint)
    if path.is_dir():
        from .bundle import read_bundle

        if tokenizer_path is not None:
            raise ValueError("Bundles always use their own tokenizer")
        state = read_bundle(path)
        kind, variant = state["tokenizer"], state["architecture"]
        tokenizer_path = path / "tokenizer.json"
        checkpoint_hash = state["checkpoint_sha256"]
    else:
        state = load_checkpoint(path)
        training = state["training_config"]
        kind, variant = training["tokenizer"], training["architecture"]
        root = Path(dataset_dir) if dataset_dir is not None else Path(training["dataset_dir"])
        tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else root / kind / "tokenizer.json"
        with path.open("rb") as source:
            checkpoint_hash = file_digest(source, "sha256").hexdigest()
    if digest(tokenizer_path.read_bytes()) != state["tokenizer_sha256"]:
        raise ValueError("Tokenizer SHA-256 differs from the checkpoint")
    try:
        tokenizer = TOKENIZERS[kind].load(tokenizer_path)
        config = ModelConfig(**state["model_config"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid tokenizer or model configuration: {exc}") from exc
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("Tokenizer vocabulary size differs from the model")
    if (asdict(config) != state["model_config"] or
            any(getattr(config, k) != v for k, v in VARIANTS[variant].items())):
        raise ValueError("Incomplete or incompatible architecture configuration")

    weights = state["model"]
    if not isinstance(weights, dict) or any(
        not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or not torch.isfinite(t).all()
        for t in weights.values()
    ):
        raise ValueError("Expected finite FP32 checkpoint weights")
    if config.tie_weights and (
        "token_embedding.weight" not in weights or "lm_head.weight" not in weights
        or not torch.equal(weights["token_embedding.weight"], weights["lm_head.weight"])
    ):
        raise ValueError("Inconsistent tied embedding and output weights")
    with torch.random.fork_rng(devices=[]):
        model = Transformer(config).float()
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Incompatible model state: {exc}") from exc
    model.to(target)
    if config.tie_weights:
        model.lm_head.weight = model.token_embedding.weight
    model.eval()
    count = model.num_parameters()
    if state.get("parameter_count", count) != count:
        raise ValueError("Checkpoint parameter count mismatch")
    identity = {
        "dataset": state.get("dataset", "tinyshakespeare"),
        "checkpoint": path.as_posix(), "checkpoint_sha256": checkpoint_hash,
        "run_id": state["run_id"], "completed_steps": state["completed_steps"],
        "dataset_sha256": state["dataset_sha256"], "split_sha256": state["split_sha256"],
        "architecture": variant, "model_config": asdict(config), "parameters": count,
        "tokenizer": kind, "tokenizer_sha256": state["tokenizer_sha256"],
    }
    return InferenceModel(model, tokenizer, identity)
