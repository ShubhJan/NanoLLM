"""Versioned state dictionaries with portable CPU loading and atomic replacement."""

from dataclasses import asdict
import math
from pathlib import Path
import pickle
import random
from tempfile import NamedTemporaryFile

import torch

from nanollm.data.documents import DATASETS

from .config import RESUME_OVERRIDES, TrainingConfig
from .steps import learning_rate

VERSION = 1
SCHEDULE = "linear-warmup-cosine-v1"


def seed_generators(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return {
        "train": torch.Generator().manual_seed(seed),
        "validation": torch.Generator().manual_seed(seed + 1),
    }


def capture_rng(generators):
    return {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        **{key: gen.get_state() for key, gen in generators.items()},
    }


def restore_rng(saved, generators):
    random.setstate(saved["python"])
    torch.set_rng_state(saved["torch"])
    if torch.cuda.is_available():
        for index, state in enumerate(saved["cuda"][:torch.cuda.device_count()]):
            torch.cuda.set_rng_state(state, index)
    for key, gen in generators.items():
        gen.set_state(saved[key])


def save_checkpoint(path: Path, state: dict):
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            torch.save(state, temp)
        Path(temp.name).replace(path)
    finally:
        Path(temp.name).unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict:
    """Load tensors and plain data only. Check progress before continuing a run."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or state.get("format_version") != VERSION:
            raise ValueError("Unsupported checkpoint format")
        required = {"run_id", "model", "optimizer", "model_config", "rng", "segments",
                    "dataset_sha256", "tokenizer_sha256", "split_sha256", "training_config",
                    "best_validation_loss", "scheduler", "completed_steps", "metrics"}
        if required - state.keys():
            raise ValueError("Incomplete checkpoint")
        if "dataset" in state and state["dataset"] not in DATASETS:
            raise ValueError("Unrecognized checkpoint dataset")
        cfg = TrainingConfig(**state["training_config"])
        step = state["completed_steps"]
        if type(step) is not int or not 0 <= step <= cfg.max_steps:
            raise ValueError("Invalid checkpoint step")
        segments = state["segments"]
        if (segments[-1]["end_step"] != step
                or segments[-1]["training_config"] != state["training_config"]):
            raise ValueError("Inconsistent checkpoint segment")
        original = segments[0]["training_config"]
        for key, value in state["training_config"].items():
            # Original Phase 4 configs predate the optional MLP width override.
            if key not in RESUME_OVERRIDES and original.get(key) != value:
                raise ValueError(f"Incompatible training setting {key}")
        if state["scheduler"] != {"name": SCHEDULE, "completed_steps": step}:
            raise ValueError("Inconsistent scheduler state")
        rows = state["metrics"]
        steps = [row["completed_steps"] for row in rows]
        if steps != sorted(set(steps)) or steps[0] != 0 or steps[-1] != step:
            raise ValueError("Invalid metric history")
        for row in rows:
            i = row["completed_steps"]
            expected = i * cfg.batch_size * cfg.context_length
            if row["cumulative_training_tokens"] != expected:
                raise ValueError("Inconsistent token count")
            # Allow last-bit differences in cosine across host math libraries.
            if i and not math.isclose(row["learning_rate"], learning_rate(cfg, i), rel_tol=1e-12):
                raise ValueError("Inconsistent learning rate")
        best = min(r["validation_loss"] for r in rows if r["validation_loss"] is not None)
        if not math.isfinite(best) or state["best_validation_loss"] != best:
            raise ValueError("Inconsistent best validation loss")
        return state
    except (pickle.UnpicklingError, EOFError, RuntimeError, IndexError, KeyError,
            TypeError, AttributeError) as exc:
        raise ValueError(f"Corrupt or incomplete checkpoint {path}") from exc


def restore(state, model, optimizer, generators, checksums):
    if state["model_config"] != asdict(model.config):
        raise ValueError("Checkpoint architecture or vocabulary differs")
    for key, expected in checksums.items():
        if state[key] != expected:
            raise ValueError(f"Checkpoint {key} differs from prepared data")
    model.load_state_dict(state["model"], strict=True)
    step = state["completed_steps"]
    groups = state["optimizer"]["param_groups"]
    expected = optimizer.param_groups[0]
    if len(groups) != 1 or any(groups[0][k] != expected[k]
                               for k in ("betas", "weight_decay", "eps", "amsgrad")):
        raise ValueError("Inconsistent AdamW configuration")
    if step and groups[0]["lr"] != state["metrics"][-1]["learning_rate"]:
        raise ValueError("Inconsistent optimizer learning rate")
    # AdamW casts moments to the parameter device and keeps its scalar step on CPU.
    optimizer.load_state_dict(state["optimizer"])
    if step:
        for param in model.parameters():
            slot = optimizer.state.get(param)
            if (not slot or slot["step"].item() != step
                    or slot["exp_avg"].shape != param.shape
                    or slot["exp_avg_sq"].shape != param.shape):
                raise ValueError("Inconsistent AdamW state")
    # Construction consumes randomness. Restore last, before drawing any batch.
    restore_rng(state["rng"], generators)
