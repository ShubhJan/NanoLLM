"""Widget-independent adapters for verified local artifacts and CPU diagnostics."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import torch

from nanollm.data.prepared import TOKENIZERS
from nanollm.inference.generation import generate
from nanollm.inference.loader import load_inference
from nanollm.inference.prompts import PROMPTS
from nanollm.inference.sampling import Sampling, probabilities
from nanollm.tokenization import ByteBPE

ROOT = Path(__file__).resolve().parents[1]
MAX_NEW = 256
MAX_ATTENTION = 20


@dataclass(frozen=True)
class Model:
    name: str
    kind: str
    sha256: str
    dataset: str = "tinyshakespeare"


# Ordered by preference. Only the reviewed best.pt snapshots may enter the loader.
MODELS = {
    "phase6-nano-bpe": Model("Nano · Modern BPE", "bpe",
        "aee2be0434a36fea1131c420004fe6b634f75163e776affe8b731eb89424596d"),
    "phase6-debug-bpe": Model("Debug · Modern BPE", "bpe",
        "bda713ed32e0eb09348b3f38e2143b3d6fa47843dbeb399c2d90e9e97e4f01ff"),
    "phase6-modern": Model("Debug · Modern character", "character",
        "cfa661e304e272958535f60f02e4be5ba88fcca29ac79c3e6d250b528c2c87e7"),
    "phase6-baseline": Model("Debug · Baseline character", "character",
        "a16bcee631563a5ec07e11ab0ecece03ca7ee3e425d861cf6e491b26080a8082"),
    "phase6-matched": Model("Debug · Matched modern character", "character",
        "8e25801b4a97285c557ec30c63c4774ac28697bf0b67890fe0e801dd2cb38d88"),
    "phase4-local-debug": Model("Debug · Modern character (Phase 4)", "character",
        "628de00df3c2a2420f26edcb9331728d2063b694e28258c226cb84eba9c7871c"),
    "phase8-lovecraft-nano": Model("Eldritch · Nano BPE", "bpe",
        "acf7478303b377f650696c089723727f1434d2cd17b6c9b1c7281db6f41652d0", "lovecraft"),
    "phase8-tinystories-nano": Model("Storyteller · Nano BPE", "bpe",
        "b0ce33454e306b23126df5842e64ef4071ca8bcad5438a3a79eda9b2d0266da7", "tinystories"),
}
TOKEN_HASHES = {
    "character": "0fbff3410d3aa3d2e54ee2bf35761b678414f9d1e3cd9484355aeff4ae3f7326",
    "bpe": "f0f410aed9e443532db59a12ede039a07dc1ea32710b69fb5244b0b61255a5f1",
}


def verified(root, relative, expected):
    path = root / relative
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing or redirected file: {relative}")
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {relative}")
    return path


DOMAINS = {
    "tinyshakespeare": "Tiny Shakespeare",
    "lovecraft": "H. P. Lovecraft",
    "tinystories": "TinyStories",
}
# Bind each reviewed BPE artifact to the ordered split digest used by the trainer.
DOMAIN_HASHES = {
    "lovecraft": (
        "88429d82d5b103be433650402e50027e4766b38f994bd0d18e73eaab93fd7ae6",
        "1f4455c947d593de80a8732faa325989daf79dc598a44fdecc65e71de2168f87"),
    "tinystories": (
        "a639bcaea8d766c088fad2d6c9887e7fc38db4db0cd58f8b7983879e361463c7",
        "1714d646bb70d5d655fba19deeaaa293a589a857cac9d5c2763966d07849b4bc"),
}


def presets(dataset):
    if dataset == "tinyshakespeare":
        return ("KING:", "ROMEO:", "JULIET:", "To be, or not to be")
    return PROMPTS[dataset]


def tokenizer_path(kind, root=ROOT, *, dataset="tinyshakespeare"):
    if dataset == "tinyshakespeare":
        expected = TOKEN_HASHES[kind]
    elif kind == "bpe":
        expected = DOMAIN_HASHES[dataset][1]
    else:
        raise ValueError("Only BPE is available for this dataset")
    return verified(root, f"data/{dataset}/{kind}/tokenizer.json", expected)


def artifacts(run, root=ROOT):
    spec = MODELS[run]
    return (verified(root, f"checkpoints/{run}/best.pt", spec.sha256),
            tokenizer_path(spec.kind, root, dataset=spec.dataset))


def discover(root=ROOT):
    available, problems = [], {}
    for run in MODELS:
        try:
            artifacts(run, root)
            available.append(run)
        except (ValueError, OSError, RuntimeError) as error:
            problems[run] = str(error)
    return available, problems


def load_model(run, root=ROOT):
    checkpoint, tokenizer = artifacts(run, root)
    bundle = load_inference(checkpoint, tokenizer, device="cpu")
    info = bundle.identity
    if (info["run_id"], info["tokenizer"], info["checkpoint_sha256"]) != (
            run, MODELS[run].kind, MODELS[run].sha256):
        raise ValueError("Model identity mismatch")
    dataset = MODELS[run].dataset
    if info["dataset"] != dataset or (dataset in DOMAIN_HASHES and
            (info["dataset_sha256"], info["tokenizer_sha256"]) != DOMAIN_HASHES[dataset]):
        raise ValueError("Model and dataset identity mismatch")
    return bundle


def load_tokenizer(kind, root=ROOT, *, dataset="tinyshakespeare"):
    return TOKENIZERS[kind].load(tokenizer_path(kind, root, dataset=dataset))


def label(tokenizer, token_id):
    """Visible whitespace and lossless labels for standalone byte fragments."""
    if isinstance(tokenizer, ByteBPE):
        raw = tokenizer.vocab[token_id]
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return "".join(f"\\x{b:02X}" for b in raw)
    else:
        text = tokenizer.characters[token_id]
    return text.replace(" ", "␣").replace("\n", "↵").replace("\t", "⇥") if (
        text.replace("\n", "").replace("\t", "").isprintable()
    ) else repr(text)[1:-1]


def policy(temperature, k, p):
    if type(k) is not int or k < 0:
        raise ValueError("Use zero to disable top-k or a positive integer.")
    return Sampling(temperature, k or None, p)


def complete(bundle, prompt, count, sampling, seed, cache):
    if type(count) is not int or not 1 <= count <= MAX_NEW:
        raise ValueError(f"Choose between 1 and {MAX_NEW} new tokens.")
    return generate(bundle.model, bundle.tokenizer, prompt, max_new_tokens=count,
                    sampling=sampling, seed=seed, use_cache=cache)


def inputs(bundle, prompt, limit):
    if bundle.model.training:
        raise ValueError("Diagnostics require evaluation mode.")
    ids = bundle.tokenizer.encode(prompt)
    if not 1 <= len(ids) <= limit:
        raise ValueError(f"Enter 1–{limit} tokens. This input has {len(ids)}.")
    return torch.tensor([ids], dtype=torch.long)


@torch.inference_mode()
def attention(bundle, prompt, layer, head):
    """Return ordered IDs and [query, key] weights from a single [B,H,T,T] layer."""
    cfg = bundle.model.config
    if not (0 <= layer < cfg.n_layers and 0 <= head < cfg.n_heads):
        raise ValueError("Layer or head outside this model.")
    x = inputs(bundle, prompt, min(cfg.context_length, MAX_ATTENTION))
    result = bundle.model(x, return_attentions=True)
    return x[0].tolist(), result.attentions[layer][0, head]


@torch.inference_mode()
def distributions(bundle, prompt, settings):
    """One forward pass, three distributions over the same vocabulary."""
    x = inputs(bundle, prompt, bundle.model.config.context_length)
    logits = bundle.model(x).logits[0, -1]
    return tuple(probabilities(logits, stage) for stage in (
        Sampling(), Sampling(settings.temperature), settings))
