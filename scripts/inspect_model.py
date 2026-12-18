"""Inspect one decoder variant on a prepared dataset."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tomllib

import torch

from nanollm.data.batches import batch
from nanollm.data.documents import DATASETS
from nanollm.data.prepared import TOKENIZERS, load_prepared
from nanollm.model import ModelConfig, ModelOutput, Transformer
from nanollm.model.config import PRESETS, VARIANTS

DATA = Path(__file__).resolve().parents[1] / "data"


def component_counts(model: Transformer) -> dict[str, int]:
    """Aggregate across blocks. A tied head adds zero unique parameters."""
    counts = {}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            parts = name.split(".")
            component = parts[2] if parts[0] == "blocks" else parts[0]
            counts[component] = counts.get(component, 0) + parameter.numel()
    counts.setdefault("lm_head", 0)
    if sum(counts.values()) != model.num_parameters():
        raise RuntimeError("Inconsistent parameter counts")
    return counts


def count_presets(presets, variant: str = "baseline", dataset="tinyshakespeare") -> None:
    for kind, tokenizer_class in TOKENIZERS.items():
        if dataset != "tinyshakespeare" and kind == "character":
            continue
        tokenizer = tokenizer_class.load(DATA / dataset / kind / "tokenizer.json")
        for preset in presets:
            config = ModelConfig.from_preset(preset, tokenizer, variant=variant)
            model = Transformer(config)
            print(variant, kind, preset, "vocab", tokenizer.vocab_size, "total", model.num_parameters(),
                  component_counts(model))


@torch.no_grad()
def verify_forward(
    model: Transformer, x: torch.Tensor, y: torch.Tensor, result: ModelOutput
) -> dict:
    """Check the supplied labels in float64 and perturb the suffix before any update."""
    logits = result.logits.double()
    selected = logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    expected = (logits.logsumexp(dim=-1) - selected).mean()
    torch.testing.assert_close(result.loss.double(), expected, atol=1e-6, rtol=0)
    cut = x.size(1) // 2
    if cut == 0:
        raise ValueError("Use at least two tokens to check prefix invariance")
    altered = x.clone()
    altered[:, cut:] = (altered[:, cut:] + 1) % model.config.vocab_size
    training = model.training
    model.eval()
    try:
        delta = (model(x).logits - model(altered).logits).abs()
    finally:
        model.train(training)
    prefix = delta[:, :cut].max().item()
    suffix = delta[:, cut:].max().item()
    if prefix != 0 or suffix == 0:
        raise RuntimeError("Only the perturbed suffix should change")
    for weights in result.attentions:
        if weights.triu(1).count_nonzero():
            raise RuntimeError("Attention assigned mass to a future token")
    batch_bytes = json.dumps([x.tolist(), y.tolist()], separators=(",", ":")).encode()
    return {
        "batch_sha256": sha256(batch_bytes).hexdigest(),
        "reference_loss": expected.item(),
        "max_prefix_delta": prefix, "max_suffix_delta": suffix,
    }


def verify_step(model: Transformer, loss: torch.Tensor) -> dict:
    """Check one unregularized update. No checkpoints or optimizer state are saved."""
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if any(p.grad is None or not torch.isfinite(p.grad).all() for p in params):
        raise RuntimeError("Missing or non-finite gradient")
    grad_norm = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in params]))
    before = [p.detach().clone() for p in params]
    optimizer.step()
    if any(not torch.isfinite(p).all() for p in params):
        raise RuntimeError("Non-finite parameter after update")
    changed = sum(not torch.equal(old, p) for old, p in zip(before, params))
    if not changed:
        raise RuntimeError("SGD did not change any parameters")
    return {
        "optimizer": "SGD", "learning_rate": optimizer.param_groups[0]["lr"],
        "finite_gradient_tensors": len(params), "gradient_l2": grad_norm.item(),
        "changed_parameter_tensors": changed,
    }


def main():
    with PRESETS.open("rb") as source:
        presets = tomllib.load(source)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="tinyshakespeare")
    parser.add_argument("--variant", choices=VARIANTS, default="baseline")
    parser.add_argument("--preset", choices=presets, default="debug")
    parser.add_argument("--tokenizer", choices=TOKENIZERS, default="character")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify", action="store_true", help="Check label alignment and causality")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--step", action="store_true", help="Check one in-memory SGD update")
    mode.add_argument("--counts", action="store_true", help="Count all default preset/tokenizer pairs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if args.counts:
        count_presets(presets, args.variant, args.dataset)
        return

    tokenizer, splits, _ = load_prepared(DATA / args.dataset, args.tokenizer)
    config = ModelConfig.from_preset(args.preset, tokenizer, variant=args.variant)
    model = Transformer(config).to(device="cpu", dtype=torch.float32)
    model.train(args.step)
    generator = torch.Generator().manual_seed(args.seed)
    x, y = batch(splits["train"], args.batch_size, args.length, generator=generator)
    with torch.set_grad_enabled(args.step):
        result = model(x, y, return_attentions=True)
    if not torch.isfinite(result.logits).all() or not torch.isfinite(result.loss):
        raise RuntimeError("Non-finite forward pass")
    report = {
        "preset": args.preset, "variant": args.variant,
        "tokenizer": args.tokenizer, "config": asdict(config),
        "seed": args.seed, "torch": torch.__version__, "threads": torch.get_num_threads(),
        "device": str(result.logits.device), "dtype": str(result.logits.dtype),
        "parameters": component_counts(model), "total": model.num_parameters(),
        "input_dtype": str(x.dtype), "input": list(x.shape), "targets": list(y.shape),
        "attention_per_layer": list(result.attentions[0].shape),
        "logits": list(result.logits.shape), "loss": result.loss.item(),
    }
    if args.verify:
        report["checks"] = verify_forward(model, x, y, result)
    if args.step:
        report["update"] = verify_step(model, result.loss)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
