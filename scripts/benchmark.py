"""Measure training or generation on a single device and save new JSON records."""

import argparse
from dataclasses import replace
from pathlib import Path
import platform

import torch

from nanollm.evaluation.benchmark import benchmark_inference, benchmark_training
from nanollm.evaluation.records import check_output, positive, save_result
from nanollm.inference.loader import load_inference
from nanollm.training.config import TrainingConfig
from nanollm.training.records import peak_process_mib, source_status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, required=True)
    common.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    common.add_argument("--cpu-threads", type=int, default=4)
    common.add_argument("--warmup", type=int, default=5)
    common.add_argument("--repeats", type=int, default=20)
    common.add_argument("--seed", type=int, default=42)
    training = modes.add_parser("train", parents=[common])
    training.add_argument("--preset", default="local_debug")
    training.add_argument("--dataset-dir")
    training.add_argument("--architecture", choices=("baseline", "modern"))
    training.add_argument("--batch-size", type=int)
    training.add_argument("--ffn-hidden-dim", type=int)
    inference = modes.add_parser("inference", parents=[common])
    inference.add_argument("--checkpoint", type=Path, required=True)
    inference.add_argument("--lengths", type=int, nargs="+", default=[48, 200])
    inference.add_argument("--prompt", default="KING:")
    args = parser.parse_args()
    try:
        check_output(args.output)
        if args.mode == "train":
            cfg = TrainingConfig.from_preset(args.preset, device=args.device,
                                              cpu_threads=args.cpu_threads, seed=args.seed)
            overrides = {k: getattr(args, k) for k in ("architecture", "batch_size", "ffn_hidden_dim", "dataset_dir")
                         if getattr(args, k) is not None}
            result = benchmark_training(replace(cfg, **overrides), args.warmup, args.repeats)
            print(result["parameter_count"], result["timing"], "peak MiB", result["peak_process_mib"],
                  "validation", result["sampled_validation_loss"])
        else:
            positive("cpu_threads", args.cpu_threads)
            torch.set_num_threads(args.cpu_threads)
            loaded = load_inference(args.checkpoint, device=args.device)
            device = loaded.model.token_embedding.weight.device
            cases = []
            for n in args.lengths:
                case = benchmark_inference(loaded, args.prompt, n, args.warmup, args.repeats, args.seed)
                print(n, "agreement", case["all_ids_match"],
                      {m: v["generation"] for m, v in case["modes"].items()}, flush=True)
                cases.append(case)
            result = {"kind": "inference", "model": loaded.identity, "device": str(device),
                      "device_name": (torch.cuda.get_device_name(device) if device.type == "cuda"
                                      else platform.processor()),
                      "precision": "float32", "python": platform.python_version(),
                      "pytorch": str(torch.__version__), "cpu_threads": torch.get_num_threads(),
                      "peak_process_mib": peak_process_mib(), "git": source_status(), "cases": cases}
        save_result(args.output, result)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
