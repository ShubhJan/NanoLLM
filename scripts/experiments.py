"""Run the controlled Debug study, audit actual budgets or sample an existing model."""

import argparse
from dataclasses import asdict
from pathlib import Path
import platform
import re
import subprocess
import sys

import torch

from nanollm.evaluation.experiments import debug_plan, run_accounting, tokenizer_stats
from nanollm.data.documents import DATASETS
from nanollm.evaluation.records import check_output, positive, save_result
from nanollm.inference.generation import generate
from nanollm.inference.loader import load_inference
from nanollm.inference.prompts import PROMPTS
from nanollm.inference.sampling import Sampling
from nanollm.training.records import source_status


def run_debug(args):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.prefix):
        raise ValueError("Invalid experiment prefix")
    plan = debug_plan(args.steps, args.seed, args.cpu_threads, args.matched, args.bpe)
    for name in plan:
        run_id = f"{args.prefix}-{name}"
        if any((Path(parent) / run_id).exists() for parent in ("results/runs", "checkpoints")):
            raise ValueError(f"Run {run_id} already exists. Choose a new prefix.")
    for name, cfg in plan.items():
        # Separate processes give each model its own peak working-set measurement.
        command = [sys.executable, "scripts/train.py", "--preset", "local_debug",
                   "--run-id", f"{args.prefix}-{name}"]
        for key, value in asdict(cfg).items():
            if value is not None:
                command.extend(["--" + key.replace("_", "-"), str(value)])
        subprocess.run(command, check=True)


def samples(args):
    positive("tokens", args.tokens)
    loaded = load_inference(args.checkpoint)
    outputs = []
    for prompt in PROMPTS[loaded.identity["dataset"]]:
        for policy in (Sampling(0), Sampling(0.8, top_k=20), Sampling(1, top_p=0.9)):
            result = generate(loaded.model, loaded.tokenizer, prompt, sampling=policy,
                              seed=args.seed, max_new_tokens=args.tokens, use_cache=True)
            outputs.append(asdict(result))
            print(repr(prompt), policy, len(result.generated_ids), "tokens", flush=True)
    return {"model": loaded.identity, "samples": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    train = modes.add_parser("train")
    train.add_argument("--prefix", default="phase6")
    train.add_argument("--steps", type=int, default=1000)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--cpu-threads", type=int, default=4)
    train.add_argument("--matched", action="store_true")
    train.add_argument("--bpe", action="store_true")
    audit = modes.add_parser("account")
    audit.add_argument("--dataset", choices=DATASETS, default="tinyshakespeare")
    audit.add_argument("--runs", nargs="+", required=True)
    audit.add_argument("--repeats", type=int, default=3)
    sample = modes.add_parser("sample")
    sample.add_argument("--checkpoint", type=Path, required=True)
    sample.add_argument("--tokens", type=int, default=128)
    sample.add_argument("--seed", type=int, default=42)
    for mode in (audit, sample):
        mode.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.mode == "train":
            run_debug(args)
            return
        torch.set_num_threads(1)
        check_output(args.output)
        if args.mode == "account":
            kinds = ("character", "bpe") if args.dataset == "tinyshakespeare" else ("bpe",)
            result = {"runs": {name: run_accounting(name) for name in args.runs},
                      "tokenizers": {kind: tokenizer_stats(Path("data") / args.dataset,
                                                          kind, args.repeats) for kind in kinds}}
        else:
            result = samples(args)
        save_result(args.output, {**result, "python": platform.python_version(),
                                  "pytorch": str(torch.__version__), "git": source_status(),
                                  "cpu_threads": torch.get_num_threads()})
    except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
