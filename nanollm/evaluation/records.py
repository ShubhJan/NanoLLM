"""Common settings and write-once JSON for local evaluation commands."""

import json
from pathlib import Path


def positive(name, value):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def check_output(path: Path):
    if path.suffix != ".json" or path.exists():
        raise ValueError(f"Choose a new .json file for results, got {path}")


def save_result(path: Path, record: dict):
    check_output(path)
    data = json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as output:
        output.write(data)
