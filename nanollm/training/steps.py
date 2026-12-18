"""One optimization step and fixed-window, token-weighted validation."""

import math

import torch

from nanollm.data.batches import batch
from .config import TrainingConfig


def select_device(request: str) -> torch.device:
    if request == "auto":
        request = "cuda" if torch.cuda.is_available() else "cpu"
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Check the GPU and PyTorch build.")
    if request not in ("cpu", "cuda"):
        raise ValueError("Expected cpu, cuda or auto")
    return torch.device(request)


def learning_rate(cfg: TrainingConfig, step: int) -> float:
    """Rate applied to one-based update step, computed before optimizer.step()."""
    if not 1 <= step <= cfg.max_steps:
        raise ValueError("Update outside the planned schedule")
    if step <= cfg.warmup_steps:
        return cfg.learning_rate * (step / cfg.warmup_steps)
    peak = max(1, cfg.warmup_steps)
    if step == peak:  # No warmup, including a one-step experiment.
        return cfg.learning_rate
    progress = (step - peak) / (cfg.max_steps - peak)
    factor = (1 + math.cos(math.pi * progress)) / 2
    return cfg.min_learning_rate + (cfg.learning_rate - cfg.min_learning_rate) * factor


def make_optimizer(model, cfg):
    # One group including biases and norms. parameters() deduplicates tied weights.
    return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate,
                             betas=(float(cfg.beta1), float(cfg.beta2)),
                             weight_decay=cfg.weight_decay, fused=False)


def train_step(model, optimizer, tokens, generator, cfg, step, device):
    """Consume one batch from the training split. Return pre-update loss and norm."""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    x, y = batch(tokens, cfg.batch_size, cfg.context_length, generator=generator)
    # Both [batch, time] matrices already include the one-token offset.
    loss = model(x.to(device), y.to(device)).loss
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError(f"Nonfinite training loss at update {step}")
    loss.backward()
    # A nonfinite element also makes the global L2 norm nonfinite.
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg.gradient_clip, error_if_nonfinite=True
    ).item()
    rate = learning_rate(cfg, step)
    for group in optimizer.param_groups:
        group["lr"] = rate
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return value, norm, rate


def validation_batches(tokens, cfg, generator):
    """Clone the saved CPU generator state to replay the same held-out windows."""
    replay = torch.Generator().set_state(generator.get_state())
    return [batch(tokens, cfg.batch_size, cfg.context_length, generator=replay)
            for _ in range(cfg.eval_batches)]


@torch.no_grad()
def evaluate(model, batches, device) -> float:
    previous = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        for x, y in batches:
            loss = model(x.to(device), y.to(device)).loss.item()
            if not math.isfinite(loss):
                raise FloatingPointError("Nonfinite validation loss")
            total += loss * y.numel()
            count += y.numel()
        if not count:
            raise ValueError("Validation requires at least one target")
        return total / count
    finally:
        model.train(previous)


def perplexity(mean_loss: float) -> float:
    try:
        return math.exp(mean_loss)
    except OverflowError:
        return math.inf
