"""Local integration check for the two Phase 8 runs. Requires the optional Lab extra."""

import argparse
from pathlib import Path
import sys

import torch

from nanollm.data.prepared import load_prepared
from nanollm.inference.loader import load_inference
from nanollm.training.checkpoint import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from playground import lab, reports


def checked(app):
    app.run()
    if app.exception or app.error or app.warning:
        raise RuntimeError((app.exception, app.error, app.warning))


def check_run(app, dataset):
    run = f"phase8-{dataset}-nano"
    spec = lab.MODELS[run]
    _, _, data = load_prepared(ROOT / "data" / dataset, spec.kind)
    summary = reports.summary(run)
    scores = reports.read(ROOT / f"results/phase8/{dataset}-validation.json")
    for name, key in (("best", "best_step"), ("latest", "completed_steps")):
        path = ROOT / "checkpoints" / run / f"{name}.pt"
        state = load_checkpoint(path)
        info = load_inference(path, dataset_dir=ROOT / "data" / dataset).identity
        assert state["optimizer"]["state"] and state["rng"]["train"].numel()
        assert info["dataset"] == dataset and info["run_id"] == run
        assert info["dataset_sha256"] == data["dataset_sha256"]
        assert info["tokenizer_sha256"] == data["tokenizer_sha256"]
        assert info["split_sha256"] == {k: v["sha256"] for k, v in data["splits"].items()}
        assert info["completed_steps"] == summary[key]
        assert any(row["model"]["checkpoint_sha256"] == info["checkpoint_sha256"]
                   for row in scores["records"])

    samples = reports.read(ROOT / f"results/phase8/{dataset}-samples.json")
    assert samples["model"]["checkpoint_sha256"] == spec.sha256
    assert len(samples["samples"]) == 9
    # Reproduce the top-k sample, including when a preset differs from the default.
    index = 0 if dataset == "lovecraft" else 1
    expected = samples["samples"][3 * index + 1]
    app.radio[0].set_value("Generate")
    checked(app)
    app.selectbox[0].select(spec.name)
    checked(app)
    prompt = lab.presets(dataset)[index]
    next(button for button in app.button if button.label == prompt).click()
    checked(app)
    assert app.text_area[0].value == prompt
    next(slider for slider in app.slider if slider.label == "Max new tokens").set_value(96)
    checked(app)
    next(button for button in app.button if button.label == "Generate").click()
    checked(app)
    request, result = app.session_state["last"]
    assert request[0] == run and result.prompt == expected["prompt"]
    assert result.generated_ids == expected["generated_ids"]
    assert result.continuation == expected["continuation"]
    for page in ("Tokens", "Attention", "Next token"):
        app.radio[0].set_value(page)
        checked(app)
        assert app.selectbox[0].value == run
    app.radio[0].set_value("Research")
    checked(app)
    app.selectbox[0].select(spec.name)
    checked(app)
    assert app.selectbox[0].value == run
    print(run, summary["status"], summary["completed_steps"], "steps,",
          len(result.generated_ids), "IDs reproduced and all five views passed")


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        raise SystemExit("Install the optional lab extra before running the integration check.")
    available, _ = lab.discover()
    if not all(f"phase8-{d}-nano" in available for d in lab.DOMAIN_HASHES):
        raise SystemExit("Restore both reviewed domain checkpoint and tokenizer pairs first.")
    torch.set_num_threads(1)
    app = AppTest.from_file(str(ROOT / "playground/app.py"), default_timeout=90)
    checked(app)
    for dataset in ("lovecraft", "tinystories"):
        check_run(app, dataset)
