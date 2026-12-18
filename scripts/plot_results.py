"""Render self-contained SVG figures from the recorded experiment JSON and CSV."""

import argparse
import csv
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

INK = "#172b45"
MUTED = "#435972"
BLUE = "#265bb4"
TEAL = "#00735e"
CORAL = "#ae4524"
GRID = "#d8e1ec"


def node(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k.replace("_", "-"): str(v) for k, v in attrs.items()})


def label(root, x, y, text, size=15, color=INK, anchor="start", bold=False):
    node(root, "text", x=x, y=y, fill=color, font_size=size, text_anchor=anchor,
         font_weight=700 if bold else 400).text = str(text)


def figure(title, detail, height):
    root = ET.Element("svg", xmlns="http://www.w3.org/2000/svg", viewBox=f"0 0 1080 {height}",
                      width="1080", height=str(height), attrib={"font-family": "Arial, sans-serif"})
    node(root, "title").text = title
    node(root, "desc").text = detail
    node(root, "rect", width=1080, height=height, fill="#f8fafc")
    label(root, 40, 46, title, 27, bold=True)
    label(root, 40, 76, detail, 16, MUTED)
    return root


def name(run):
    cfg = run["config"]
    size = cfg["model"].title()
    variant = cfg["architecture"].title()
    tokens = "BPE" if cfg["tokenizer"] == "bpe" else "char"
    width = cfg["ffn_hidden_dim"]
    return f"{size} {variant} {tokens}" + (f" F{width}" if width else "")


def curves(runs):
    root = figure("Learning curves", "Nats per token within each tokenizer. X axes count optimizer "
                  "updates. Each training point is one logged batch.", 118 + 198 * len(runs))
    for i, (run_id, run) in enumerate(runs.items()):
        with (Path("results/runs") / run_id / "metrics.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        end = run["summary"]["completed_steps"]
        if int(rows[-1]["completed_steps"]) != end or not end:
            raise ValueError(f"Incomplete curve for {run_id}")
        top = 111 + i * 198
        label(root, 40, top + 17, name(run), 16, bold=True)
        label(root, 40, top + 52, "Training batch", 15, BLUE)
        label(root, 40, top + 78, "Sampled validation", 15, CORAL)
        label(root, 40, top + 114, f"{end:,} updates", 15, MUTED)
        peak = math.ceil(max(float(r[k]) for r in rows for k in ("training_loss", "validation_loss")
                             if r[k]))
        for v in (0, peak / 2, peak):
            y = top + 140 * (1 - v / peak)
            node(root, "line", x1=300, y1=y, x2=995, y2=y, stroke=GRID)
            label(root, 287, y + 5, f"{v:g}", 14, MUTED, "end")
        for step in (0, end // 2, end):
            label(root, 300 + 695 * step / end, top + 164, f"{step:,}", 14, MUTED, "middle")
        for field, color in (("training_loss", BLUE), ("validation_loss", CORAL)):
            points = [(300 + 695 * int(r["completed_steps"]) / end,
                       top + 140 * (1 - float(r[field]) / peak)) for r in rows if r[field]]
            node(root, "polyline", points=" ".join(f"{x:.2f},{y:.2f}" for x, y in points),
                 fill="none", stroke=color, stroke_width=2.5)
            if field == "validation_loss":
                for x, y in points:
                    node(root, "circle", cx=x, cy=y, r=3.4, fill=color)
                label(root, 1004, points[-1][1] + 5, f"{float(rows[-1][field]):.3f}", 15, color)
    return root


def bars(root, y, title, entries, fmt, color):
    label(root, 40, y, title, 19, bold=True)
    scale = 590 / max(v for _, v in entries)
    for i, (title, value) in enumerate(entries):
        line = y + 20 + i * 36
        label(root, 40, line + 16, title)
        node(root, "rect", x=310, y=line, height=20, width=value * scale, rx=3, fill=color)
        label(root, 322 + value * scale, line + 16, format(value, fmt), bold=True)


def architecture(runs):
    char = [r for r in runs.values() if r["config"]["model"] == "debug"
            and r["config"]["tokenizer"] == "character"]
    root = figure("Debug character models", "One seed. Lower validation loss is better. "
                  "The F suffix marks a changed feedforward width.", 240 + 72 * len(char))
    bars(root, 125, "Final sampled cross-entropy · nats per character",
         [(name(r), r["summary"]["validation_loss"]) for r in char], ".4f", TEAL)
    bars(root, 192 + 36 * len(char), "Unique trainable parameters",
         [(name(r), r["summary"]["parameter_count"]) for r in char], ",d", BLUE)
    return root


def resources(runs):
    root = figure("Parameters and training throughput", "Active training time only. Token sizes, "
                  "batch sizes and contexts differ between configurations.", 240 + 72 * len(runs))
    bars(root, 125, "Unique trainable parameters",
         [(name(r), r["summary"]["parameter_count"]) for r in runs.values()], ",d", BLUE)
    bars(root, 192 + 36 * len(runs), "Training targets per second",
         [(name(r), r["summary"]["training_tokens_per_second"]) for r in runs.values()], ",.0f", TEAL)
    return root


def inference(records, runs):
    rows = [(name(runs[r["model"]["run_id"]]), c) for r in records for c in r["cases"]]
    root = figure("Greedy generation throughput", "Generated tokens per second including prefill. "
                  "Each row pairs the same prompt and output budget.", 164 + 72 * len(rows))
    label(root, 310, 112, "Uncached", 16, BLUE, bold=True)
    label(root, 462, 112, "Cached", 16, TEAL, bold=True)
    scale = 600 / max(v["generation"]["tokens_per_second"] for _, c in rows for v in c["modes"].values())
    for i, (title, case) in enumerate(rows):
        y = 132 + 72 * i
        label(root, 40, y + 17, title, bold=True)
        label(root, 40, y + 41, f"{case['generated_tokens']} new tokens", 14, MUTED)
        for j, (mode, color) in enumerate((("uncached", BLUE), ("cached", TEAL))):
            speed = case["modes"][mode]["generation"]["tokens_per_second"]
            node(root, "rect", x=310, y=y + 25*j, height=19, width=speed * scale, rx=3, fill=color)
            label(root, 320 + speed * scale, y + 15 + 25*j, f"{speed:.1f}", 15, color)
    return root


def cache(records, runs):
    rows = [(name(runs[r["model"]["run_id"]]), r) for r in records]
    root = figure("Context and KV storage", "Single-sequence FP32 tensor payload. "
                  "Allocator, model weights and temporary copies are excluded.", 240 + 72 * len(rows))
    bars(root, 125, "Configured maximum context · tokens",
         [(title, r["model"]["model_config"]["context_length"]) for title, r in rows], "d", BLUE)
    bars(root, 192 + 36 * len(rows), "Largest observed live key and value tensors · KiB",
         [(title, max(trial["live_kv_bytes"] for c in r["cases"]
                      for trial in c["modes"]["cached"]["trials"]) / 1024)
          for title, r in rows], ",.1f", TEAL)
    return root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/phase6"))
    args = parser.parse_args()
    directory = args.results
    runs = json.loads((directory / "accounting.json").read_bytes())["runs"]
    records = [json.loads(path.read_bytes()) for path in sorted(directory.glob("inference-*.json"))]
    if not records:
        parser.error("Need at least one inference-*.json record")
    figures = {"loss": curves(runs), "architecture": architecture(runs),
               "resources": resources(runs), "inference": inference(records, runs),
               "cache": cache(records, runs)}
    target = directory / "charts"
    target.mkdir(exist_ok=True)
    if any((target / f"{key}.svg").exists() for key in figures):
        parser.error("Charts already exist. Choose a fresh results directory.")
    for key, root in figures.items():
        ET.indent(root)
        with (target / f"{key}.svg").open("xb") as output:
            ET.ElementTree(root).write(output, encoding="utf-8")


if __name__ == "__main__":
    main()
