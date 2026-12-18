"""Read recorded measurements only. Each report can fail independently."""

import csv
import json
import math

from .lab import MODELS, ROOT

RESULTS = ROOT / "results"


def read(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def metric(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError("Invalid measurement")
    return value


def summary(run, folder=RESULTS):
    data = read(folder / "runs" / run / "summary.json")
    if data["run_id"] != run or data["status"] not in ("completed", "budget"):
        raise ValueError("Inconsistent run summary")
    return data


def best_loss(info, folder=RESULTS):
    data = summary(info["run_id"], folder)
    if data["best_step"] != info["completed_steps"] or data["parameter_count"] != info["parameters"]:
        raise ValueError("Summary does not match this checkpoint")
    return metric(data["best_validation_loss"])


def aligned_bpb(info, folder=RESULTS):
    """Fetch only the score for this exact best snapshot, never a run's latest by default."""
    if info["run_id"].startswith("phase8-"):
        name = info["dataset"]
        report = read(folder / "phase8" / f"{name}-validation.json")
        if report["split"] == "validation":
            for row in report["records"]:
                if row["model"]["checkpoint_sha256"] == info["checkpoint_sha256"]:
                    return metric(row["bits_per_byte"])
        raise ValueError("No held-out score for this checkpoint")
    name = "validation-nano-best" if info["run_id"] == "phase6-nano-bpe" else "validation"
    data = read(folder / "phase6" / f"{name}.json")
    if data["split"] == "validation" and data["aligned_bytes"] is True:
        for record in data["records"]:
            if record["model"]["checkpoint_sha256"] == info["checkpoint_sha256"]:
                return metric(record["bits_per_byte"])
    raise ValueError("No aligned score for this checkpoint")


def losses(run, folder=RESULTS):
    with (folder / "runs" / run / "metrics.csv").open(encoding="utf-8", newline="") as file:
        rows = []
        for item in csv.DictReader(file):
            step = metric(int(item["completed_steps"]))
            for name in ("training", "validation"):
                value = item[f"{name}_loss"]
                if value != "":
                    rows.append({"Step": step, "Split": name.title(), "Loss": metric(float(value))})
    if {r["Split"] for r in rows} != {"Training", "Validation"}:
        raise ValueError("Incomplete loss series")
    return rows


def comparison(folder=RESULTS):
    data = read(folder / "phase6/validation.json")
    if data["split"] != "validation" or data["aligned_bytes"] is not True:
        raise ValueError("Expected aligned validation results")
    rows = []
    for item in data["records"]:
        model = item["model"]
        run = model["run_id"]
        report = summary(run, folder)
        if (report["completed_steps"] != model["completed_steps"]
                or report["parameter_count"] != model["parameters"]):
            raise ValueError("Validation and training records disagree")
        rows.append([MODELS[run].name, metric(model["parameters"]), metric(model["completed_steps"]),
                     f'{metric(item["bits_per_byte"]):.4f}',
                     f'{metric(report["training_tokens_per_second"]):,.0f}'])
    if not rows:
        raise ValueError("No validation results")
    return rows


def efficiency(folder=RESULTS):
    data = read(folder / "phase6/accounting.json")["tokenizers"]
    rows = []
    for kind in ("character", "bpe"):
        for split in ("train", "validation"):
            record = data[kind]["splits"][split]
            rows.append([kind, split, metric(record["bytes"]), metric(record["tokens"]),
                         f'{metric(record["bytes_per_token"]):.3f}'])
    return rows


def benchmarks(name, folder=RESULTS):
    data = read(folder / "phase6" / f"inference-{name}.json")
    if data["model"]["run_id"] != f"phase6-{name}" or not data["cases"]:
        raise ValueError("Missing or mismatched benchmark")
    rows = []
    for case in data["cases"]:
        rates = [metric(case["modes"][mode]["generation"]["tokens_per_second"])
                 for mode in ("uncached", "cached")]
        rows.append([MODELS[data["model"]["run_id"]].name, metric(case["generated_tokens"]),
                     *(f"{rate:,.1f}" for rate in rates)])
    return rows


def domain_summary(run, folder=RESULTS):
    spec = MODELS[run]
    record = summary(run, folder)
    info = dict(run_id=run, dataset=spec.dataset, checkpoint_sha256=spec.sha256)
    return dict(status=record["status"], steps=metric(record["completed_steps"]),
                tokens=metric(record["cumulative_training_tokens"]),
                best_step=metric(record["best_step"]), bpb=aligned_bpb(info, folder),
                loss=metric(record["validation_loss"]),
                rate=metric(record["training_tokens_per_second"]))


def test_status(folder=RESULTS):
    source = next((f"phase{phase}/tests.json" for phase in (9, 8)
                   if (folder / f"phase{phase}/tests.json").is_file()), "phase7/tests.json")
    data = read(folder / source)
    if type(data["passed"]) is not int or data["passed"] < 1:
        raise ValueError("Expected a positive test count")
    fields = ("recorded", "command", "python", "torch", "streamlit")
    if not all(isinstance(data[k], str) and data[k] for k in fields):
        raise ValueError("Incomplete test provenance")
    return dict(data, source=source)
