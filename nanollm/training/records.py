"""Small, inspectable records kept apart from binary model state."""

import csv
from io import StringIO
import os
from pathlib import Path
import platform
import subprocess
import sys

import torch

from nanollm.data.corpus import atomic_write, write_json


def source_status():
    source = Path(__file__).resolve().parents[2]
    if not (source / ".git").exists():
        # An installed wheel has no checkout. Never attribute an enclosing
        # virtual environment's repository to this training run.
        return {"commit": None, "dirty": None}

    # Scope the ownership exception to this source checkout and read-only calls.
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={source.as_posix()}", *args],
            cwd=source, stderr=subprocess.DEVNULL, text=True, timeout=10
        ).strip()

    try:
        return {"commit": git("rev-parse", "HEAD"),
                "dirty": bool(git("status", "--porcelain", "--untracked-files=normal"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def environment(device, cfg):
    available = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "pytorch": str(torch.__version__),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "cpu_threads": torch.get_num_threads(),
        "device": str(device),
        "device_name": (torch.cuda.get_device_name(device) if device.type == "cuda"
                        else platform.processor() or platform.machine()),
        "cuda_available": available,
        "cuda_build": torch.version.cuda,
        "precision": "float32",
        "seeds": {"python": cfg.seed, "torch": cfg.seed, "train": cfg.seed,
                  "validation": cfg.seed + 1, "cuda": cfg.seed if available else None},
        "git": source_status(),
    }


def peak_process_mib():
    """Process high-water mark, including Python, data preparation and PyTorch."""
    if sys.platform == "win32":
        import ctypes as c

        class Counters(c.Structure):
            _fields_ = [("size", c.c_uint32), ("faults", c.c_uint32),
                        ("peak", c.c_size_t), ("remaining", c.c_size_t * 7)]

        info = Counters()
        if c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(-1), c.byref(info), c.sizeof(info)):
            return info.peak / 2**20
    elif sys.platform == "linux":
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return None


def write_metrics(path, rows):
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write(path, buffer.getvalue().encode())


def finish_run(logs, weights, metadata, rows, segments):
    """Rebuild the final reports even if the last process stopped after saving."""
    best = min((r for r in rows if r["validation_loss"] is not None),
               key=lambda r: r["validation_loss"])
    summary = {
        "run_id": metadata["run_id"], "status": segments[-1]["status"],
        "parameter_count": metadata["parameter_count"],
        "initial_validation_loss": rows[0]["validation_loss"],
        "initial_validation_perplexity": rows[0]["validation_perplexity"],
        "best_validation_loss": best["validation_loss"], "best_step": best["completed_steps"],
        "elapsed_wall_time": sum(s["elapsed_wall_time"] for s in segments),
        "peak_process_mib": max((s["peak_process_mib"] for s in segments
                                 if s["peak_process_mib"] is not None), default=None),
        "checkpoint_bytes": {f: (weights / f).stat().st_size for f in ("latest.pt", "best.pt")},
        **rows[-1],
    }
    write_json(logs / "environment.json", {"segments": segments})
    write_json(logs / "summary.json", summary)
    return summary
