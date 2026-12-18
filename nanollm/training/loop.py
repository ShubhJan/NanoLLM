"""Single-device FP32 training with a completed-update checkpoint boundary."""

from dataclasses import asdict
from datetime import datetime, timezone
from filecmp import cmp
import json
import math
from pathlib import Path
import re
from statistics import median
from time import perf_counter
from uuid import uuid4

import torch

from nanollm.data.corpus import write_json
from nanollm.data.prepared import load_prepared
from nanollm.model import Transformer
from .checkpoint import (SCHEDULE, VERSION, capture_rng, load_checkpoint, restore,
                         save_checkpoint, seed_generators)
from .config import RESUME_OVERRIDES, TrainingConfig
from .records import environment, finish_run, peak_process_mib, write_metrics
from .steps import (evaluate, make_optimizer, perplexity, select_device, train_step,
                    validation_batches)


def _directories(root, cfg, run_id, resume):
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", run_id):
        raise ValueError("Use letters, digits, underscores and hyphens for run_id")
    logs = root / cfg.output_dir / run_id
    weights = root / "checkpoints" / run_id
    if resume:
        if Path(resume).resolve() != (weights / "latest.pt").resolve():
            raise ValueError(f"Resume from {weights / 'latest.pt'} in this checkout")
        if logs.exists() and not (logs / "config.json").is_file():
            raise ValueError("Existing log directory has no run configuration")
    elif logs.exists() or weights.exists():
        raise FileExistsError(f"Run {run_id} already exists. Resume or choose a new ID.")
    return logs, weights


def _metric(step, tokens, seconds, update, validation):
    loss, norm, rate = update
    ppl = perplexity(validation) if validation is not None else None
    return {
        "completed_steps": step, "cumulative_training_tokens": tokens,
        "training_loss": loss, "gradient_norm": norm, "learning_rate": rate,
        "validation_loss": validation, "validation_perplexity": "inf" if ppl == math.inf else ppl,
        "elapsed_training_time": seconds,
        "training_tokens_per_second": tokens / seconds if seconds else None,
    }


def _reason(step, cfg, stop_after, stop_requested, elapsed):
    if step == cfg.max_steps:
        return "completed"
    if stop_requested and stop_requested():
        return "interrupted"
    if stop_after is not None and step >= stop_after:
        return "paused"
    if cfg.wall_time_seconds is not None and elapsed >= cfg.wall_time_seconds:
        return "budget"
    return None


def _recover_run(state, logs, weights, metadata):
    """Treat latest.pt as authoritative if a write was interrupted."""
    experiment = {**metadata, "training_config": state["segments"][0]["training_config"]}
    if logs.exists() and json.loads((logs / "config.json").read_bytes()) != experiment:
        raise ValueError("Run directory belongs to a different experiment")
    best = state["best_validation_loss"]
    best_step = next(r["completed_steps"] for r in state["metrics"] if r["validation_loss"] == best)
    best_path = weights / "best.pt"
    if best_step == state["completed_steps"]:
        if not best_path.exists() or not cmp(weights / "latest.pt", best_path, shallow=False):
            save_checkpoint(best_path, state)
    elif not best_path.is_file():
        raise ValueError("Restore the matching best.pt alongside latest.pt")
    if not logs.exists():
        logs.mkdir(parents=True)
        write_json(logs / "config.json", experiment)
    write_metrics(logs / "metrics.csv", state["metrics"])


def train(cfg: TrainingConfig | None = None, *, root=Path("."), run_id=None,
          resume=None, overrides=None, stop_after=None, stop_requested=None):
    """Start a fresh run or continue latest.pt with its original planned horizon.

    stop_after is an absolute count. The wall budget applies per invocation.
    A safe stop finishes the current update and a final evaluation and save.
    """
    start = perf_counter()
    state = None
    if resume:
        if cfg is not None or run_id is not None:
            raise ValueError("Resume uses the saved configuration and run ID")
        overrides = overrides or {}
        if set(overrides) - RESUME_OVERRIDES:
            raise ValueError(f"Allowed resume overrides are {sorted(RESUME_OVERRIDES)}")
        state = load_checkpoint(Path(resume))
        cfg = TrainingConfig(**(state["training_config"] | overrides))
        run_id = state["run_id"]
    elif cfg is None or overrides:
        raise ValueError("Provide a resolved TrainingConfig for a new run")
    elif run_id is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:8]

    step = state["completed_steps"] if state else 0
    if stop_after is not None and (type(stop_after) is not int
                                   or not step < stop_after <= cfg.max_steps):
        raise ValueError("stop_after must be a future step within max_steps")
    logs, weights = _directories(Path(root), cfg, run_id, resume)
    device = select_device(cfg.device)
    torch.set_num_threads(cfg.cpu_threads)
    generators = seed_generators(cfg.seed)
    tokenizer, splits, report = load_prepared(Path(root) / cfg.dataset_dir, cfg.tokenizer)
    if any(len(tokens) <= cfg.context_length for tokens in splits.values()):
        raise ValueError("Each split needs at least context_length + 1 tokens")
    checksums = {key: report[key] for key in ("dataset_sha256", "tokenizer_sha256")}
    if "dataset" in report and (state is None or "dataset" in state):
        checksums["dataset"] = report["dataset"]
    checksums["split_sha256"] = {k: v["sha256"] for k, v in report["splits"].items()}
    model_cfg = cfg.model_config(tokenizer)
    model = Transformer(model_cfg).to(device=device, dtype=torch.float32)
    if model_cfg.tie_weights:
        model.lm_head.weight = model.token_embedding.weight
    optimizer = make_optimizer(model, cfg)
    metadata = {"run_id": run_id, "model_config": asdict(model_cfg),
                "parameter_count": model.num_parameters(), **checksums}
    rows, segments = [], []
    best = math.inf
    if state:
        restore(state, model, optimizer, generators, checksums)
        _recover_run(state, logs, weights, metadata)
        rows, segments = state["metrics"], state["segments"]
        best = state["best_validation_loss"]
        del state
    print(f"run={run_id} device={device} parameters={model.num_parameters()} "
          f"logs={logs} checkpoints={weights}", flush=True)
    if step == cfg.max_steps:
        return finish_run(logs, weights, metadata, rows, segments)

    fixed = validation_batches(splits["validation"], cfg, generators["validation"])
    segment = {"start_step": step, "stop_after": stop_after,
               "environment": environment(device, cfg), "training_config": asdict(cfg)}
    segments.append(segment)
    if not resume:
        logs.mkdir(parents=True)
        write_json(logs / "config.json", {**metadata, "training_config": asdict(cfg)})
        weights.mkdir(parents=True)
    write_json(logs / "environment.json", {"segments": segments})
    seconds = rows[-1]["elapsed_training_time"] if rows else 0.0
    step_seconds = []
    update = (None, None, None)
    tokens_per_step = cfg.batch_size * cfg.context_length
    # A fresh run starts with validation at step zero. A resume starts with
    # the next update, even when the checkpoint came from the initial evaluation.
    first = step + 1 if resume else 0
    for step in range(first, cfg.max_steps + 1):
        if step:
            before = perf_counter()
            update = train_step(model, optimizer, splits["train"], generators["train"],
                                cfg, step, device)
            step_seconds.append(perf_counter() - before)
            seconds += step_seconds[-1]
        reason = _reason(step, cfg, stop_after, stop_requested, perf_counter() - start)
        validate = step % cfg.eval_interval == 0 or bool(reason)
        save = step % cfg.checkpoint_interval == 0 or bool(reason)
        if not (validate or save or step % cfg.log_interval == 0):
            continue
        validation = evaluate(model, fixed, device) if validate else None
        improved = validate and validation < best
        if improved:
            best = validation
        row = _metric(step, step * tokens_per_step, seconds, update, validation)
        rows.append(row)
        write_metrics(logs / "metrics.csv", rows)
        print(f"step={step} batch_loss={row['training_loss']} validation={validation} "
              f"tokens/s={row['training_tokens_per_second']}", flush=True)
        if save or improved:
            if step_seconds:
                segment.update(mean_step_ms=1000 * sum(step_seconds) / len(step_seconds),
                               median_step_ms=1000 * median(step_seconds))
            segment.update(end_step=step, elapsed_wall_time=perf_counter() - start,
                           peak_process_mib=peak_process_mib(), status=reason or "running")
            snapshot = {
                **metadata, "format_version": VERSION, "training_config": asdict(cfg),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": {"name": SCHEDULE, "completed_steps": step},
                "completed_steps": step, "best_validation_loss": best,
                "rng": capture_rng(generators), "metrics": rows, "segments": segments,
            }
            save_checkpoint(weights / "latest.pt", snapshot)
            if improved:
                save_checkpoint(weights / "best.pt", snapshot)
        if reason:
            break

    return finish_run(logs, weights, metadata, rows, segments)
