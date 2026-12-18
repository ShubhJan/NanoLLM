"""Local inference exports. SHA-256 detects changes, it does not authenticate a sender."""

from hashlib import file_digest
import json
from pathlib import Path
import pickle
import re
from shutil import rmtree
from uuid import uuid4

import torch

from nanollm.data.corpus import write_json
from nanollm.data.documents import DATASETS
from nanollm.data.prepared import TOKENIZERS
from nanollm.model.config import VARIANTS

FILES = ("config.json", "tokenizer.json", "weights.pt")
FIELDS = ("run_id", "completed_steps", "architecture", "dataset", "dataset_sha256",
          "split_sha256", "tokenizer", "tokenizer_sha256", "model_config", "checkpoint_sha256")


def checksum(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def export_bundle(checkpoint, output, tokenizer_path=None):
    """Publish a complete directory locally only after strict reload succeeds."""
    from .loader import load_inference

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Choose an unused bundle directory: {output}")
    source = load_inference(checkpoint, tokenizer_path)
    metadata = {key: source.identity[key] for key in FIELDS}
    metadata["parameter_count"] = source.model.num_parameters()
    output.parent.mkdir(parents=True, exist_ok=True)
    # Inherit the chosen release folder's ACL. A private Windows temp
    # directory would keep its creator-only ACL even after a rename.
    folder = output.parent / f".bundle-{uuid4().hex}"
    folder.mkdir()
    try:
        write_json(folder / "config.json", metadata)
        source.tokenizer.save(folder / "tokenizer.json")
        torch.save(dict(source.model.state_dict()), folder / "weights.pt")
        write_json(folder / "manifest.json", {
            "format": "nanollm-inference", "version": 1,
            "sha256": {name: checksum(folder / name) for name in FILES},
        })
        loaded = load_inference(folder)
        original = source.model.state_dict()
        if any(not torch.equal(original[k], v) for k, v in loaded.model.state_dict().items()):
            raise ValueError("Exported weights differ from training checkpoint")
        folder.rename(output)
    finally:
        if folder.exists():
            rmtree(folder)
    return checksum(output / "manifest.json")


def read_bundle(folder):
    """Read only fixed files. The shared loader checks shapes, ties, dtype and vocabulary."""
    expected = {*FILES, "manifest.json"}
    if {p.name for p in folder.iterdir()} != expected or any(
        not (folder / name).is_file() or (folder / name).is_symlink() for name in expected
    ):
        raise ValueError("Unexpected or missing inference bundle files")
    manifest = json.loads((folder / "manifest.json").read_bytes())
    if not isinstance(manifest, dict) or manifest.get("format") != "nanollm-inference" or (
        type(manifest.get("version")) is not int or manifest["version"] != 1
    ):
        raise ValueError("Unsupported inference bundle")
    hashes = {name: checksum(folder / name) for name in FILES}
    if manifest.get("sha256") != hashes:
        raise ValueError("Inference bundle SHA-256 mismatch")
    state = json.loads((folder / "config.json").read_bytes())
    try:
        if (set(state) != {*FIELDS, "parameter_count"} or state["dataset"] not in DATASETS
                or state["architecture"] not in VARIANTS or state["tokenizer"] not in TOKENIZERS
                or state["tokenizer_sha256"] != hashes["tokenizer.json"]
                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", state["run_id"])
                or type(state["completed_steps"]) is not int or state["completed_steps"] < 0
                or type(state["parameter_count"]) is not int or state["parameter_count"] < 1
                or set(state["split_sha256"]) != {"train", "validation"}
                or not all(re.fullmatch("[0-9a-f]{64}", h) for h in
                           [state["checkpoint_sha256"], state["dataset_sha256"],
                            *state["split_sha256"].values()])):
            raise ValueError("Invalid inference metadata")
        state["model"] = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
    except (TypeError, KeyError, AttributeError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        raise ValueError("Invalid inference bundle") from exc
    return state
