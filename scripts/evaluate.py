"""Score validation streams. Use --start-byte for a common scored byte suffix."""

import argparse
from pathlib import Path
import platform

import torch

from nanollm.data.prepared import load_prepared
from nanollm.evaluation.records import check_output, positive, save_result
from nanollm.evaluation.validation import evaluate_stream
from nanollm.inference.loader import load_inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", nargs="+", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, help="Override the checkpoint's dataset location")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--start-byte", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        check_output(args.output)
        positive("cpu_threads", args.cpu_threads)
        torch.set_num_threads(args.cpu_threads)
        records = []
        for path in args.checkpoint:
            loaded = load_inference(path, device=args.device, dataset_dir=args.dataset_dir)
            info = loaded.identity
            root = args.dataset_dir or Path("data") / info["dataset"]
            _, streams, data = load_prepared(root, info["tokenizer"])
            if (info["dataset_sha256"] != data["dataset_sha256"]
                    or info["tokenizer_sha256"] != data["tokenizer_sha256"]
                    or info["split_sha256"]["validation"] != data["splits"]["validation"]["sha256"]):
                raise ValueError("Validation corpus, tokenizer or stream differs from checkpoint")
            metrics = evaluate_stream(loaded.model, streams["validation"], loaded.tokenizer,
                                      batch_size=args.batch_size, stride=args.stride,
                                      start_byte=args.start_byte)
            records.append({"model": info, "device": str(loaded.model.token_embedding.weight.device),
                            **metrics})
            print(info["run_id"], metrics, flush=True)
        aligned = len({r["scored_sha256"] for r in records}) == 1
        save_result(args.output, {"split": "validation", "aligned_bytes": aligned,
                                  "python": platform.python_version(), "pytorch": str(torch.__version__),
                                  "cpu_threads": torch.get_num_threads(), "precision": "float32",
                                  "records": records})
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
