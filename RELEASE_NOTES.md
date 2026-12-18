# NanoLLM 0.1.0

**Local release candidate · 18 December 2026.** No tag, public release or
weight distribution has been made. See the [quick start](README.md#quick-start)
and [reproduction guide](REPRODUCING.md).

## Highlights

- Character and byte BPE pipelines with held-out validation data.
- Baseline and modern causal decoders, AdamW training and resumable checkpoints.
- Four sampling controls, inspectable attention, explicit KV caching and a
  local Streamlit Lab with four [screenshots](README.md#explore-nanollm-lab).
- [Eight CPU experiments](RESEARCH_REPORT.md#experiment-index) across three
  literary domains. Nano reaches 924,288 parameters. The Shakespeare Nano
  run processed 8,192,000 training targets.
- Export trusted training checkpoints into smaller, portable inference
  directories. The inference CLI accepts both formats. Training recovery
  still requires a training checkpoint.

## Portability and validation

The wheel now includes TOML presets. Run metadata avoids attributing the
installed wheel to an unrelated enclosing repository. The Phase 5 replay
uses a separate output directory and protects prior measurements. Missing
artifact errors give actionable CLI diagnostics.

The existing 173 tests passed before the audit. The [expanded suite](results/phase9/tests.json)
passed all 177 tests on Windows with Python 3.12.10 and PyTorch 2.14.1+cpu.
A clean copy outside the checkout passed without data, checkpoints,
network access during tests or Streamlit. The optional Lab also opened
without weights after installation. All eight original local models generated
text. The [CI workflow](.github/workflows/tests.yml) was checked locally.
GitHub-hosted execution, Linux and CUDA remain unverified.

## Local bundle verification

Under `release-artifacts/v0.1.0/`, each ignored directory contains only
`weights.pt`, `config.json` with provenance, `tokenizer.json` and
`manifest.json`. Sizes sum file lengths. Each replay used the installed
wheel away from the original checkpoints and data, with seed 42, temperature
0.8, top-k 20 and caching. The generated IDs and text matched a saved sample.

| Directory | Selected step | Bytes | Replayed IDs | SHA-256 of manifest |
|---|---:|---:|---:|---|
| shakespeare-nano | 3,750 | 3,716,645 | 128 | `bb92e2555efc1b56bc7e97b3b12682e2a1eba94076fdae4f11bf1e3c14180e75` |
| eldritch-nano | 2,750 | 3,716,673 | 96 | `aed7e89d418112e59303a22fa814fcf7c509249dc6c6e6342a2ea5f3a9677a5f` |
| storyteller-nano | 3,085 | 3,716,686 | 96 | `de87e42bbae4ef00072d8126b343e1397a7bd1cb860a794f32d77e366f25d35c` |

Checksums detect corruption. Verify the source of a manifest independently
and load only trusted artifacts. These exports omit optimizer state, training
RNG state, local paths and raw text. [Export instructions](REPRODUCING.md#portable-inference).

## Before public release

- Review [data attribution](ATTRIBUTION.md), generated samples, screenshots,
  third-party notices and any future redistribution of weights separately.
  Project licensing requires owner approval.
- The working copy redacts a local profile path from an old progress entry.
  It remains in local Git history starting at `c23d4e6`. Review history and
  author metadata before sharing it. No historical metrics were edited.
- Interpret results as single-seed validation measurements. Eldritch stopped
  at 2,990 updates and Storyteller at 3,085 of 4,000 planned updates each.
  Neither has an independent test score. Model selection switches domains
  by loading separate weights. A shared style-conditioned model remains future work.
