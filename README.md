# NanoLLM

**A decoder-only Transformer built from PyTorch primitives, from raw UTF-8 to the next token.** NanoLLM connects the math of a GPT-style decoder to a working training loop, reproducible CPU experiments and an interactive research lab.

[Quick start](#quick-start) · [Experiments](RESEARCH_REPORT.md) · [Reproduction guide](REPRODUCING.md) · [Learning roadmap](INTERVIEW_PREP.md) · [Release notes](RELEASE_NOTES.md)

![NanoLLM Lab generating an unedited Shakespeare continuation on a local CPU](docs/images/generation.png)

*The local Lab running the 924,288-parameter Shakespeare Nano checkpoint. The screenshot shows a single interactive request. The benchmark below uses repeated trials.*

## What the project demonstrates

- **From-scratch tokenization.** Character IDs and global byte-level BPE with deterministic merges, train-only vocabulary fitting and byte-exact round trips.
- **Two decoder architectures.** Learned positions, LayerNorm and GELU in the baseline. Rotary positions (RoPE), RMSNorm and SwiGLU in the modern variant. Both implement causal attention directly.
- **Recoverable training.** AdamW, gradient clipping, warmup and cosine decay, fixed validation windows, separate random generators and atomic best/latest checkpoints.
- **Inspectable inference.** Greedy, temperature, top-k and nucleus sampling, explicit per-layer key/value caches, attention maps and token probability comparisons.
- **Reproducibility.** Eight locally trained checkpoints across three domains, saved measurements and [177 offline tests](results/phase9/tests.json). Code and small reports are separate from raw data and weights.

## Architecture

```mermaid
flowchart LR
    A[Training text] --> B[Character or byte BPE]
    B --> C[Token embeddings]
    C --> D[Pre-norm causal attention + residual]
    D --> E[Pre-norm MLP + residual]
    E -->|Next block| D
    E --> F[Final norm + tied output head]
    F --> G[Next-token cross-entropy]
    F --> H[Sampler]
    H -->|Append token| C
```

A batch has shape `[B,T]`. Each block preserves `[B,T,D]`. The head produces `[B,T,V]` logits over vocabulary size `V`. During training, each target is one token ahead of its input. [Trace the implementation](nanollm/model/transformer.py).

## Models and findings

| Nano model | Training corpus | Updates | Training targets | Selected step | Validation bits/byte |
|---|---|---:|---:|---:|---:|
| [Shakespeare](results/phase6/validation-nano-best.json) | Tiny Shakespeare | 4,000 | 8,192,000 | 3,750 | 2.19091 |
| [Eldritch](results/phase8/lovecraft-validation.json) | Eight Lovecraft works | 2,990 | 6,123,520 | 2,750 | 2.13593 |
| [Storyteller](results/phase8/tinystories-validation.json) | 5,000 TinyStories | 3,085 | 6,318,080 | 3,085 | 1.24851 |

Each Nano has 924,288 trainable parameters, four blocks, four heads, 128 positions and a separate 512-ID BPE vocabulary. Checkpoint selection used sampled validation loss. The table shows systematic validation for that snapshot. The corpora differ, so these numbers cannot rank the models. Eldritch and Storyteller stopped at their time budgets before the planned 4,000 updates.

**Architecture experiment.** On the same Shakespeare character targets, the 75,328-parameter baseline reached 3.4685 bits/byte. A modern decoder with a narrower MLP reached 2.9581 with 75,136 parameters. The [five-run study](results/phase6/validation.json) separates this comparison from the wider modern MLP. One seed and multiple simultaneous design changes limit causal conclusions.

**CPU inference experiment.** For the final Shakespeare Nano on one CPU thread, caching increased aggregate throughput by **1.59×** for 48 new tokens and **1.83×** for 160. Each mode used one warmup and 20 timed greedy trials from `KING:`. The cache rebuilds after the context fills. In the longer baseline Debug experiment it slowed generation. [Nano trial records](results/phase6/inference-nano-bpe.json) · [Baseline trial records](results/phase6/inference-baseline.json)

## Quick start

Use Python 3.12 from the repository root. Install the desired PyTorch build first. These PowerShell commands use the verified Windows CPU configuration.

```powershell
py -3.12 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install --no-deps -e .
& $py -m pip check
& $py -m unittest discover -s tests -v
```

The tests require no literary downloads, GPU or trained weights. See the [Linux and cloud setup](REPRODUCING.md#linux-and-cloud-cuda) for other environments. CUDA execution remains unverified.

### Train, evaluate and generate

A fresh checkout includes research reports. **Weights and datasets are excluded.** The following example downloads Tiny Shakespeare, prepares a character tokenizer and trains a small Debug decoder. Use a new run ID and evaluation filename for each fresh run.

```powershell
& $py scripts/prepare.py prepare character
& $py scripts/train.py --preset local_debug --run-id my-debug
& $py scripts/evaluate.py --checkpoint checkpoints/my-debug/best.pt --output artifacts/my-debug-eval.json
& $py scripts/generate.py --checkpoint checkpoints/my-debug/best.pt --prompt "KING:" --max-new-tokens 64 --seed 42 --use-cache
```

[Prepare the other domains](REPRODUCING.md#reproduce-phase-8) · [Reproduce the Nano experiment](REPRODUCING.md#reproduce-phase-6) · [Export an inference bundle](REPRODUCING.md#portable-inference)

### Explore NanoLLM Lab

```powershell
& $py -m pip install -e ".[lab]"
& $py -m streamlit run playground/app.py
```

Open [127.0.0.1:8501](http://127.0.0.1:8501). **Research** works immediately from the saved reports. Model views require matching local checkpoints and tokenizers pinned in the [reviewed registry](playground/lab.py). The CLI accepts your own trusted training runs directly. See [Lab setup](REPRODUCING.md#launch-nanollm-lab) for registry details.

| Token boundaries | Causal attention | Research dashboard |
|---|---|---|
| [![Character and BPE comparison](docs/images/tokens.png)](docs/images/tokens.png) | [![One attention head with future keys masked](docs/images/attention.png)](docs/images/attention.png) | [![Training curves and domain results](docs/images/research.png)](docs/images/research.png) |

## Repository map

| Location | Start here |
|---|---|
| [Data](nanollm/data/) and [tokenization](nanollm/tokenization/) | Provenance, document splits, token IDs and batches |
| [Model](nanollm/model/) and [configs](configs/) | Attention, positional encoding, normalization and decoder presets |
| [Training](nanollm/training/) and [inference](nanollm/inference/) | Optimization, recovery, sampling, bundles and KV caching |
| [Evaluation](nanollm/evaluation/) and [results](results/) | Validation coverage, experiment records and CPU timings |
| [Scripts](scripts/), [Lab](playground/) and [tests](tests/) | Commands, UI and offline verification |

## Scope and attribution

These small models can repeat passages, invent words and lose narrative continuity. The experiments use a single seed and validation splits with no independent test corpus. Historical source material may contain prejudicial language. Future work includes more authors and a shared model with explicit style conditioning.

Data sources are [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), [Project Gutenberg](https://www.gutenberg.org/ebooks/author/34724) and [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). See [attribution and release considerations](ATTRIBUTION.md). Project licensing awaits owner approval. No weights or raw texts are distributed here.
