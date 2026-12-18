"""Generate from a training checkpoint or a local inference bundle directory."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import torch

from nanollm.data.corpus import write_json
from nanollm.inference.generation import generate
from nanollm.inference.loader import load_inference
from nanollm.inference.sampling import Sampling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/phase4-local-debug/best.pt"))
    parser.add_argument("--tokenizer", type=Path, help="matching tokenizer.json, if relocated")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--greedy", action="store_true")
    choice.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--stop", action="append", default=[], help="repeat for multiple stop strings")
    parser.add_argument("--diagnostics", action="store_true", help="record or print chosen probabilities")
    parser.add_argument("--output", type=Path, help="new JSON file for this generation")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if args.output and (args.output.suffix.lower() != ".json" or args.output.exists()):
        parser.error("--output must be an unused .json path")
    try:
        torch.set_num_threads(args.cpu_threads)
        sampling = Sampling(0 if args.greedy else args.temperature, args.top_k, args.top_p)
        loaded = load_inference(args.checkpoint, args.tokenizer, device=args.device)
        result = generate(loaded.model, loaded.tokenizer, args.prompt, sampling=sampling,
                          max_new_tokens=args.max_new_tokens, seed=args.seed, use_cache=args.use_cache,
                          stop_strings=args.stop, diagnostics=args.diagnostics)
        if args.output:
            write_json(args.output, {"model": loaded.identity, "cpu_threads": torch.get_num_threads(),
                                     "pytorch": str(torch.__version__), **asdict(result)})
    except (ValueError, OSError, RuntimeError, TypeError) as exc:
        parser.error(str(exc))

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print(result.prompt + result.continuation)
    info = loaded.identity
    print(f"{info['architecture']} | {info['parameters']:,} parameters | {result.settings['device']} | "
          f"prompt {len(result.prompt_ids)} tokens ({result.truncated_prompt_tokens} truncated) | "
          f"generated {len(result.generated_ids)} tokens | {result.duration_seconds:.6f} s | "
          f"{result.tokens_per_second:.2f} tokens/s | cache {args.use_cache} | "
          f"{result.cache_rebuilds} rebuilds", file=sys.stderr)
    if args.diagnostics and not args.output:
        for token, prob in zip(result.generated_ids, result.probabilities):
            print(f"id={token} probability={prob:.8g}", file=sys.stderr)


if __name__ == "__main__":
    main()
