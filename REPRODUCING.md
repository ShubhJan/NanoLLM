# Reproducing NanoLLM

[Project overview](README.md) · [Research evidence](RESEARCH_REPORT.md) · [Dataset rights](ATTRIBUTION.md)

## Set up and verify the CPU environment

From a fresh checkout on Windows with Python 3.12, run these commands in
PowerShell at the project root. Skip the first line if the environment exists.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m pip check
$python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Push-Location ..
try { & $python -I -c "import nanollm, torch; print(nanollm.__file__, torch.__version__)" }
finally { Pop-Location }
```

A virtual environment gives this project its own installed packages. Using its
Python explicitly avoids activation and leaves the base installation alone.
Select `.venv\Scripts\python.exe` in your editor. Editable mode links imports
to the working tree, so Python source edits take effect on the next run.
NanoLLM declares no mandatory runtime dependencies. The separate CPU installation and
`--no-deps` keep control of the PyTorch build.

The final check leaves the checkout temporarily and uses isolated Python mode
to ensure the editable install provides the import. The tests check tensors
(arrays of numbers), automatic differentiation (computing derivatives) and a
single optimizer step (changing a parameter using its derivative).
See [Progress](PROGRESS.md) for the observed package versions.

## Linux and cloud CUDA

For a Linux CPU environment, the following commands mirror the CI job.
The local audit ran on Windows. Linux and CUDA execution remain unverified.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install --no-deps -e .
python -m pip check
python -m unittest discover -s tests -v
```

For a separate **NVIDIA GPU** environment, check `nvidia-smi` first.
Use a provider's compatible CUDA-enabled PyTorch or the installation
command for the host and CUDA runtime from the [PyTorch selector](https://pytorch.org/get-started/locally/).
Skip the CPU wheel above in this environment. In a private cloud runtime
with the checkout as the current directory, verify the actual runtime
before allocating a training run.

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
python -m pip install --no-deps -e .
python -m pip check
python -m unittest discover -s tests -v
python scripts/prepare.py prepare bpe
python scripts/train.py --preset cloud_nano --device cuda --run-id my-cloud-nano
```

The [notebook guide](notebooks/cloud_training.md) covers private storage
and checkpoint transfer. Budget, device availability and remote runtime
persistence depend on the host. Logs from a CPU run cannot establish
GPU performance.

## Portable inference

From PowerShell with an installed checkout and trusted local weights,
choose a **new** bundle path. The exporter refuses to overwrite files.
The original three review bundles used `release-artifacts/v0.1.0/`
with the names below. This example uses a separate destination.

```powershell
$py = '.\.venv\Scripts\python.exe'
$runs = @{
    'shakespeare-nano' = 'phase6-nano-bpe'
    'eldritch-nano' = 'phase8-lovecraft-nano'
    'storyteller-nano' = 'phase8-tinystories-nano'
}
foreach ($name in $runs.Keys) {
    & $py scripts/export_bundle.py --checkpoint "checkpoints/$($runs[$name])/best.pt" --output "release-artifacts/local/$name"
}
& $py scripts/generate.py --checkpoint release-artifacts/local/eldritch-nano --prompt "Beyond the ancient walls" --seed 42 --temperature 0.8 --top-k 20 --max-new-tokens 96 --use-cache
```

For a fresh Debug run, substitute `--checkpoint checkpoints/my-debug/best.pt`
and `--output release-artifacts/local/my-debug`. The directory contains
`weights.pt` (FP32 state dictionary only), `tokenizer.json`, `config.json`
(architecture, step, domain and source digests) and `manifest.json`
(file integrity and format version). It has no training optimizer, random
state, local source paths or raw text. A bundle cannot resume training.

Copy the complete directory only to an authorized local location. With the
NanoLLM wheel and the correct PyTorch runtime installed, inference is
independent of the source checkout.

```python
from nanollm.inference.loader import load_inference
from nanollm.inference.generation import generate

bundle = load_inference("eldritch-nano")
sample = generate(bundle.model, bundle.tokenizer, "Beyond the ancient walls",
                  max_new_tokens=32, seed=42, use_cache=True)
print(sample.prompt + sample.continuation)
```

Keep the printed manifest hash separately. Compare it with
`Get-FileHash -Algorithm SHA256 <path-to-manifest>` before loading a
relocated copy. Local checks detect corruption. Anyone able to replace
the files could also replace their unsigned manifest. Load only artifacts
from a trusted source. The Lab continues to use reviewed training snapshots.

## Launch NanoLLM Lab

Start in the repository root with the CPU environment above. The optional
`lab` extra pins Streamlit 1.68.0. Install it once using PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install --dry-run --only-binary=:all: streamlit==1.68.0
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: streamlit==1.68.0
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m streamlit run playground/app.py
```

With the environment active, `python -m streamlit run playground/app.py`
is equivalent. Open [NanoLLM Lab](http://127.0.0.1:8501). Stop with Ctrl+C.
The root [.streamlit/config.toml](.streamlit/config.toml) binds to loopback,
disables telemetry and runs headless. No external model service, sign-in,
key or network download is required to use the installed app with local files.

**Local files.** A checkout includes the research reports. Weights and
prepared tokenizers are Git-ignored. Restore trusted `checkpoints/<run>/best.pt`
and `data/<dataset>/<kind>/tokenizer.json` from the recorded runs.
The [registry](playground/lab.py) checks both hashes, prefers `phase6-nano-bpe`,
then checks `phase6-debug-bpe`, `phase6-modern`, `phase6-baseline`,
`phase6-matched` and `phase4-local-debug`. Eldritch and Storyteller use
`phase8-lovecraft-nano` and `phase8-tinystories-nano`, each with its
own `bpe/tokenizer.json`. Independently trained weights
require review and new registry hashes. Never substitute a downloaded file
based on its name. No training corpus, optimizer setup or token streams are needed.

| View | Try this |
|---|---|
| Generate | The first visit runs `KING:` with seed 42, temperature 0.8, top-k 20, top-p 1, cache enabled and 128 new tokens. Select a preset or type a prompt, adjust the controls and press Generate. Download the original prompt and continuation together as UTF-8. |
| Tokens | Inspect the selected model's vocabulary and saved BPE merges. Shakespeare also offers a side-by-side character view. Try `नमस्ते 😃`. The character view reports unknown symbols. BPE shows incomplete UTF-8 fragments in hex. |
| Attention | Choose a layer and head. Each row weights the visible key positions for one query. Crosses mark future keys. Use 1–20 tokens. |
| Next token | Compare original, temperature-scaled and filtered probabilities at the final position. Set top-k to 0 to disable it and top-p to 1 to retain the full remaining mass. |
| Research | Choose a run for loss curves. Read the domain summaries, Shakespeare comparisons, efficiency and cache tables and the [recorded suite status](results/phase9/tests.json). |

**Limits and troubleshooting.** These small models can repeat
or stop mid-word. Generation runs synchronously on CPU, with 1–256 new
tokens and a rolling context. Greedy decoding disables the sampling controls.
Diagnostics reject overlong inputs so the plotted positions stay exact.
Shorten the text or choose BPE for unsupported characters. Use Research
even if no checkpoint is available. For a missing report restore its
original JSON or CSV from `results/`. For a checksum warning restore the
matching reviewed files. If imports fail, verify the interpreter and install
the optional dependency above. Restart after source changes because file
watching is off. If port 8501 is occupied, append `--server.port 8502`
and open the same loopback address on port 8502.

For an independently trained Shakespeare checkpoint, review the training
summary, model, corpus and tokenizer first. Compute `Get-FileHash` for
`checkpoints/<run>/best.pt` and the tokenizer. In `playground/lab.py`,
add a `Model` entry with the exact local run ID, a display name, tokenizer
kind and lowercase checkpoint digest. Confirm the tokenizer matches the
existing `TOKEN_HASHES` entry. Keep the new run's original summary under
`results/runs/<run>/`. Use a distinct ID outside the reserved `phase6-`
and `phase8-` experiment prefixes. Restart the app. Never change a pin
just to suppress an error. Use the CLI for unregistered trusted runs.

## Reproduce Phase 8

From the project root, use the existing CPU environment. No additional
Python packages are needed. The first preparation needs network access.
The Lab, verification, training and evaluation work offline with the local
artifacts. The [research report](RESEARCH_REPORT.md#phase-8-domain-models)
lists the exact editions, licenses, split assignments, results and limitations.
Historical texts and model output can contain offensive language.

### Prepare or verify the domains

```powershell
$py = '.\.venv\Scripts\python.exe'
foreach ($d in 'lovecraft','tinystories') {
    & $py scripts/prepare.py prepare bpe --dataset $d
    & $py scripts/verify_tokens.py bpe --dataset $d
    & $py scripts/prepare.py inspect bpe --dataset $d
}
```

Each `data/<dataset>/` directory holds `raw/`, `manifest.json`, separate
`train.txt` and `validation.txt` files, and `bpe/` with `tokenizer.json`,
`stats.json` and two little-endian uint16 streams. Cached source bytes
must match the pinned SHA-256 values. If a server stops supporting ranges
or an edition changes, acquisition fails. Restore the verified original
bytes and receipts or review the replacement before changing the pins.
The code never falls back to downloading the full TinyStories file.

### Reproduce the CPU runs

The report writers require **new output paths**. These commands show the
same settings with fresh `replay8-` run IDs and ignored report paths. Keep the
saved evidence and use a new prefix for any independent experiments.
Use the generation commands below directly to try the existing models.

```powershell
$py = '.\.venv\Scripts\python.exe'
foreach ($d in 'lovecraft','tinystories') {
    & $py scripts/prepare.py inspect bpe --dataset $d --report "artifacts/replay8/$d-data.json"
}
foreach ($trial in 'lovecraft','lovecraft-repeat') {
    foreach ($b in 8,16) {
        & $py scripts/benchmark.py train --preset cloud_nano --dataset-dir data/lovecraft --batch-size $b --device cpu --cpu-threads 4 --warmup 5 --repeats 20 --output "artifacts/replay8/$trial-b$b.json"
    }
}
foreach ($d in 'lovecraft','tinystories') {
    $run = "replay8-$d-nano"
    & $py scripts/train.py --preset cloud_nano --run-id $run --dataset-dir "data/$d" --batch-size 16 --device cpu --cpu-threads 4 --max-steps 4000 --wall-time-seconds 900 --seed 42
    & $py scripts/evaluate.py --checkpoint "checkpoints/$run/best.pt" "checkpoints/$run/latest.pt" --dataset-dir "data/$d" --output "artifacts/replay8/$d-validation.json"
    & $py scripts/experiments.py sample --checkpoint "checkpoints/$run/best.pt" --tokens 96 --seed 42 --output "artifacts/replay8/$d-samples.json"
}
```

`--dataset lovecraft` is shorthand for `--dataset-dir data/lovecraft`
in the trainer. Budget stops save `latest.pt` after the last complete
optimizer step. To continue a budget-limited run later, use
`& $py scripts/train.py --resume "checkpoints/$run/latest.pt" --wall-time-seconds 900`
with the intended run ID. This grants another time budget, advances the
same schedule and can change the best snapshot. Preserve the original
artifacts and review new hashes before changing the Lab registry.

### Try the existing domain checkpoints

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/generate.py --checkpoint checkpoints/phase8-lovecraft-nano/best.pt --prompt "Beyond the ancient walls" --temperature 0.8 --top-k 20 --seed 42 --max-new-tokens 96 --use-cache
& $py scripts/generate.py --checkpoint checkpoints/phase8-tinystories-nano/best.pt --prompt "One day, a small fox" --temperature 0.8 --top-k 20 --seed 42 --max-new-tokens 96 --use-cache
& $py -m unittest discover -s tests -v
& $py scripts/verify_domains.py
& $py -m streamlit run playground/app.py
```

The optional `verify_domains.py` integration check needs both original
domain checkpoint pairs, prepared data, saved samples and the Lab extra.
Select Eldritch or Storyteller in Generate, then choose a preset. Tokens,
Attention and Next token follow the model selection. The two domains use
different ID mappings despite identical vocabulary sizes.

## Reproduce Phase 6

The [research report](RESEARCH_REPORT.md) includes the measurements,
charts, sampling conditions and limitations. The commands below run locally
from the checkout root in PowerShell. They require the existing environment
and both [prepared tokenizers](#reproduce-phase-1). The first group creates
new training runs. Skip it when the checkpoints already exist. Each new
experiment needs unused run IDs and output paths. Examples use `replay6`
in place of the original `phase6` prefix. Change the prefix and output directory
consistently throughout. Keep the `-nano-bpe`, `-baseline`, `-modern`,
`-matched` and `-debug-bpe` suffixes.

### Training experiments

The Nano pilot measures disposable training steps in three separate
processes. Each process performs five warmup updates, then 20 timed updates.
The full Nano run starts from fresh seeded weights. The preset name
`cloud_nano` selects the dimensions and optimizer defaults. The explicit
device flag keeps the work local. The original 4,000-step schedule is
preserved if a wall limit pauses training.

```powershell
foreach ($b in 4,8,16) {
  .\.venv\Scripts\python.exe scripts/benchmark.py train --preset cloud_nano --device cpu --cpu-threads 4 --batch-size $b --warmup 5 --repeats 20 --output "artifacts/replay6/pilot-b$b.json"
  if ($LASTEXITCODE -ne 0) { throw 'Training pilot failed' }
}
.\.venv\Scripts\python.exe scripts/train.py --preset cloud_nano --device cpu --cpu-threads 4 --batch-size 16 --max-steps 4000 --wall-time-seconds 900 --run-id replay6-nano-bpe
.\.venv\Scripts\python.exe scripts/experiments.py train --prefix replay6 --steps 1000 --seed 42 --cpu-threads 4 --matched --bpe
```

The Debug command launches each model in its own process. It always
compares baseline and modern characters at the same width. `--matched`
adds modern characters with SwiGLU width 96, and `--bpe` adds modern
Debug with BPE. Change `--steps`, `--seed` and `--cpu-threads` for smaller
or repeated studies. New training segments record mean and median update
time in `environment.json`. For an incomplete Nano segment use
`.\.venv\Scripts\python.exe scripts/train.py --resume checkpoints/replay6-nano-bpe/latest.pt --wall-time-seconds 900`
when a further time allocation is available.

### Evaluate and inspect existing runs

The scorer verifies the checkpoint against the prepared corpus, validation
IDs and tokenizer. By default it scores all validation tokens after the first.
The first comparison below starts at the shared *byte* boundary 3. The
second includes the two additional reachable character targets. BPE already
starts at byte 3. No test split is implied. Use `--stride` to change the
number of new targets per window after the first full window, or
`--batch-size` to change how many windows are evaluated together.

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --checkpoint checkpoints/replay6-baseline/latest.pt checkpoints/replay6-modern/latest.pt checkpoints/replay6-matched/latest.pt checkpoints/replay6-debug-bpe/latest.pt checkpoints/replay6-nano-bpe/latest.pt --start-byte 3 --cpu-threads 4 --output artifacts/replay6/validation.json
.\.venv\Scripts\python.exe scripts/evaluate.py --checkpoint checkpoints/replay6-baseline/latest.pt checkpoints/replay6-modern/latest.pt checkpoints/replay6-matched/latest.pt --cpu-threads 4 --output artifacts/replay6/validation-characters.json
.\.venv\Scripts\python.exe scripts/evaluate.py --checkpoint checkpoints/replay6-nano-bpe/best.pt --cpu-threads 4 --output artifacts/replay6/validation-nano-best.json
.\.venv\Scripts\python.exe scripts/experiments.py account --runs replay6-baseline replay6-modern replay6-matched replay6-debug-bpe replay6-nano-bpe --repeats 3 --output artifacts/replay6/accounting.json
.\.venv\Scripts\python.exe scripts/experiments.py sample --checkpoint checkpoints/replay6-nano-bpe/best.pt --tokens 128 --seed 42 --output artifacts/replay6/nano-samples.json
```

The accounting script replays the saved training sampler, verifies its
final RNG state and counts target bytes with repetitions. It times encoding
with each saved tokenizer. The sample command saves all nine continuations
from the chosen checkpoint, using the three Phase 5 prompts and policies.
For a single prompt, run
`.\.venv\Scripts\python.exe scripts/generate.py --checkpoint checkpoints/replay6-nano-bpe/best.pt --prompt "KING:" --temperature 0.8 --top-k 20 --seed 42 --max-new-tokens 128 --use-cache`.

### Inference comparisons and charts

Each mode gets a warmup, then the runner alternates which mode goes first.
The JSON contains individual trials, median and nearest-rank p95 latency,
aggregate generated tokens/s, live KV storage, estimated payload and rebuild
counts. Prefill ends after the initial model call. Time to first token ends
after selection of the first ID. Both start after prompt encoding. The
charts use the accounting and inference files plus the original training
CSVs. They require only the Python standard library.

```powershell
foreach ($name in 'baseline','modern','nano-bpe') {
  .\.venv\Scripts\python.exe scripts/benchmark.py inference --checkpoint "checkpoints/replay6-$name/latest.pt" --cpu-threads 1 --prompt "KING:" --lengths 48 160 --warmup 1 --repeats 20 --output "artifacts/replay6/inference-$name.json"
  if ($LASTEXITCODE -ne 0) { throw 'Inference benchmark failed' }
}
.\.venv\Scripts\python.exe scripts/plot_results.py --results artifacts/replay6
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Reproduce Phase 5

Run from the checkout root in PowerShell. The examples use the existing
checkpoint and matching character tokenizer. Both are local, ignored files.
On another machine, copy the two files and give their paths to
`--checkpoint` and `--tokenizer`. No corpus, prepared streams or optimizer
construction is needed. Without a tokenizer override, its path comes from
the saved dataset directory and tokenizer kind.

```powershell
$py = '.\.venv\Scripts\python.exe'
$ckpt = 'checkpoints/phase4-local-debug/best.pt'
$tok = 'data/tinyshakespeare/character/tokenizer.json'
& $py scripts/generate.py --checkpoint $ckpt --tokenizer $tok --prompt "KING:" --max-new-tokens 200 --temperature 0.8 --top-k 20 --seed 42 --device cpu --cpu-threads 1 --use-cache
& $py scripts/generate.py --checkpoint $ckpt --prompt "ROMEO:" --max-new-tokens 200 --greedy --no-use-cache
& $py scripts/generate.py --checkpoint $ckpt --prompt "To be" --max-new-tokens 200 --temperature 1 --top-p 0.9 --seed 42 --use-cache
& $py scripts/generate.py --checkpoint $ckpt --prompt "KING:" --max-new-tokens 48 --stop "." --stop "!" --diagnostics --output artifacts/example.json
& $py -m unittest discover -s tests -v
```

The CLI writes prompt plus continuation to standard output and run statistics
to standard error. Use a new JSON filename for each `--output`. It records
settings, identities, text, IDs, timings and optionally the probability of
each selected ID under the filtered distribution. Without a file, diagnostics
go to standard error. The default is uncached, temperature 1, unrestricted
sampling, seed 42 and one CPU thread. Device choices are `cpu`, `cuda` and
`auto`. Only CPU has been verified.

To repeat all three settings on all three prompts and the fixed CPU timing
comparison, run the following command. Choose a new directory for each replay.

```powershell
& $py scripts/phase5.py --output-dir artifacts/phase5-replay
```

### Generation and sampling

[load_inference](nanollm/inference/loader.py) uses the existing restricted
checkpoint reader. It checks the tokenizer SHA-256, vocabulary, architecture
and FP32 weights, reconstructs the saved configuration and loads the state
strictly. It restores tied weights after device placement and selects
evaluation mode. Use trusted artifacts. The training checkpoint also contains
optimizer state, which the reader deserializes on CPU and inference discards.

```python
from nanollm.inference.generation import generate
from nanollm.inference.loader import load_inference
from nanollm.inference.sampling import Sampling

loaded = load_inference("checkpoints/phase4-local-debug/best.pt")
result = generate(loaded.model, loaded.tokenizer, "KING:", max_new_tokens=200,
                  sampling=Sampling(temperature=0.8, top_k=20), seed=42, use_cache=True)
print(result.prompt, result.continuation, sep="")
```

The public generator accepts one nonempty string or a list of complete,
decodable prompt IDs. It preserves the entire prompt and conditions on its
last C IDs, where C is the model context. Unknown characters raise an error.
At each step it uses the **last** row of the vocabulary logits and appends
one sampled ID. There is no EOS token. An optional stop string matches
only the continuation and includes the whole token that completed the match.
BPE joins generated bytes before decoding with UTF-8 replacement. Stop
detection buffers unfinished code points across token boundaries.

The [sampler](nanollm/inference/sampling.py) follows this order.

1. `--greedy` or temperature zero chooses the smallest ID at the maximum
   logit. Otherwise divide logits by a finite positive temperature.
2. Keep the top k scores when specified. k must be a positive integer.
   Values above V keep the entire vocabulary. Ties favor smaller IDs.
3. Normalize those candidates. For 0 < p ≤ 1 keep the shortest
   descending prefix reaching p, including the crossing token. At p = 1
   skip this filter. Renormalize and draw with a request-local generator
   on the logits device. Seeds do not guarantee identical outputs across
   platforms or PyTorch builds.

### KV caching and the context boundary

The reference path recomputes the last C IDs on every step. The cached path
prefills once and normally processes only the newest ID. For direct use,
create `KVCache(model.config.n_layers)` from [cache.py](nanollm/inference/cache.py)
and call `model.forward_cached(ids, cache)` in evaluation mode. Each call
appends the new [B,T] chunk to the same cache and returns [B,T,V] logits.
This lower-level API supports equal-length batch rows. Use a fresh cache
per request. Both generation paths disable gradient recording.

Each layer retains keys and values shaped [B,H,S,Dh], with B rows, H heads,
S past positions and Dh features per head. For T new positions, scores are
Qnew × Kallᵀ / √Dh with shape [B,H,T,S+T]. Query i may use keys j ≤ S+i.
Learned positions and new rotary Q/K start at S. Past keys are already
rotated. Values are never rotated. These tensors stay outside model weights
and saved state.

When another input would exceed C, generation discards the cache and
recomputes the last C IDs at positions 0 through C−1. Retained hidden states
may still encode the removed token. Rebuilding avoids that mismatch and
can erase the speed advantage. See the [actual CPU measurements](RESEARCH_REPORT.md#phase-5-cpu-measurements).

## Reproduce Phase 4

Use PowerShell at the checkout root. On a fresh setup, run the environment
commands above and prepare the character data. Skip preparation for a valid
cache. The trainer verifies the corpus, tokenizer and both streams on load.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/prepare.py download
& $py scripts/prepare.py prepare character
& $py scripts/train.py --help
& $py scripts/train.py --preset local_debug --run-id debug42 --stop-after 50 --wall-time-seconds 600
& $py scripts/train.py --resume checkpoints/debug42/latest.pt --wall-time-seconds 580
Get-Content results/runs/debug42/summary.json
Import-Csv results/runs/debug42/metrics.csv | Where-Object validation_loss | Format-Table
Get-ChildItem checkpoints/debug42
& $py -m unittest discover -s tests -v
```

The measured run used ID `phase4-local-debug`. The example uses a fresh
ID so it can coexist with the saved report. Omit `--run-id` for an automatic
name. The CLI prints the log and checkpoint directories. The first training
command pauses at update 50 of the original 1,000. The second restores the run at
update 51. Wall limits are per invocation, including setup inside the trainer.
Ctrl+C or a time limit requests a stop at an update boundary. Allow time for
final validation and saving. A forced process kill can lose work since the
most recent save.

### Training presets and overrides

These [TOML settings](configs/training.toml) are starting points. All use
the modern architecture, dropout 0, AdamW, seed 42 and FP32.

| Preset | Model and tokens | Device | B × T | Updates | Peak → final rate | Warmup |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| local_debug | Debug character | CPU | 8 × 64 | 1,000 | 0.001 → 0.0001 | 30 |
| cloud_nano | Nano BPE | CUDA | 16 × 128 | 5,000 | 0.0003 → 0.00003 | 100 |
| cloud_small | Small BPE | CUDA | 16 × 256 | 10,000 | 0.0003 → 0.00003 | 200 |

For a new run, use any configuration field with underscores replaced by
hyphens. Keep warmup shorter than the planned run and T within the model
context. Each split needs at least T + 1 tokens. For example, to run a
short baseline or change the tokenizer on CPU, use

```powershell
& $py scripts/train.py --preset local_debug --architecture baseline --max-steps 20 --warmup-steps 2 --batch-size 2 --seed 7 --device cpu
& $py scripts/prepare.py prepare bpe
& $py scripts/train.py --preset local_debug --tokenizer bpe --max-steps 40 --batch-size 4 --device auto
```

`auto` chooses CUDA if available and CPU otherwise. Explicit `cuda`
requires available CUDA hardware and a compatible PyTorch build. Only CPU
has been exercised. See the [Colab/Kaggle guide](notebooks/cloud_training.md)
for source transfer, runtime checks, persistent storage and Windows import.
After those checks, the independent cloud commands are

```bash
python -m pip install --no-deps -e .
python scripts/prepare.py download
python scripts/prepare.py prepare bpe
python scripts/train.py --preset cloud_nano --device cuda --run-id nano42
python scripts/train.py --preset cloud_small --device cuda --run-id small42
```

### From batches to checkpoints

1. [The trainer](nanollm/training/loop.py) initializes a seeded decoder.
   Each update samples B training windows of T tokens. The existing batch
   generator supplies [B,T] integer inputs and next-token targets. The
   decoder consumes raw [B,T,V] logits and the already shifted targets for
   cross-entropy, where V counts vocabulary entries.
2. [The update](nanollm/training/steps.py) clears gradients, checks the loss,
   backpropagates and clips the global gradient L2 norm to 1. Nonfinite loss
   or gradients abort the update. AdamW uses one group of unique parameters,
   including biases and normalization scales, with betas (0.9, 0.95) and
   decoupled weight decay 0.01. This keeps the update rule uniform.
3. The rate is set **before** one-based update s. For warmup W > 0, updates
   1 through W use peak × s/W. With W = 0 the first update uses the peak.
   Cosine decay reaches the minimum at the final planned step. A one-step
   run uses the peak. Only successful updates count towards the schedule.
4. At step zero, evaluation intervals and safe stops, the same 16 sampled
   validation batches are scored with dropout and gradients disabled.
   Python, torch and the independent train generator use the configured
   seed. Validation uses seed + 1. Evaluation restores the prior mode.
   Perplexity is exp(token-weighted mean cross-entropy), recorded as
   `inf` on overflow. Compare it only within a tokenizer.
5. Under `results/runs/<id>/`, `config.json` holds the original configuration
   and hashes, `environment.json` records each segment and `summary.json`
   reports the completed segment and cumulative run totals. In `metrics.csv`,
   training loss is for one batch before the update, gradient norm is before
   clipping and validation loss is after the update. Blanks mean unmeasured.
   Throughput counts training targets per active training second, excluding
   validation, logging and checkpoint writes.

### Safe continuation

The [checkpoint code](nanollm/training/checkpoint.py) atomically replaces
`checkpoints/<id>/latest.pt` at checkpoint intervals, new best scores and
safe stops. `best.pt` keeps the lowest sampled validation loss. Transfer
both files together. The versioned state includes weights, AdamW moments,
schedule and completed step, best loss, resolved settings, checksums, metric
history and Python, torch, CUDA when available, and both batch RNG states.
Load only your own trusted files. Loading uses `weights_only=True` on CPU.

Resume in place from `latest.pt`. The saved step determines the next rate.
Only `--device`, `--cpu-threads`, `--dataset-dir` and `--wall-time-seconds`
can override saved settings. A new `--stop-after` can pause at a later
absolute step. The model, vocabulary, hashes and horizon must match.
The checkpoint restores the CSV history, discarding any newer unsaved
rows. Repeating a completed resume verifies state without further updates.
Changing hardware, thread count or PyTorch version can change outcomes.

## Reproduce Phase 1

From the checkout root in PowerShell, run the following commands. Only the
first download needs network access. Each tokenizer works independently.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/prepare.py download
& $py scripts/prepare.py prepare character
& $py scripts/prepare.py inspect character
& $py scripts/prepare.py demo character
& $py scripts/prepare.py prepare bpe
& $py scripts/prepare.py inspect bpe
& $py scripts/prepare.py demo bpe
& $py scripts/verify_tokens.py character
& $py scripts/verify_tokens.py bpe
& $py -m unittest discover -s tests -v
```

`download` verifies the pinned SHA-256 and preserves every input byte. It
allows three attempts with a 20-second socket timeout and writes atomically.
If the cached raw file fails validation, inspect it and move the damaged
cache aside before downloading again. Keep the source local. See the
[study notes](RESEARCH_REPORT.md) for provenance and rights limitations.

`prepare` fits on the chronological training portion only and reuses a matching
cache. To remeasure or repair prepared files, run
`& $py scripts/prepare.py prepare bpe --refit` (or substitute `character`).
`inspect` and `demo` reload, verify checksums and decode both complete splits
without refitting. The separate `verify_tokens.py` repeats the fit in memory,
compares every ID and prints process peak memory on Windows.

[Data settings](configs/data.toml) set a 65,536-byte BPE training prefix,
512 target IDs and a batch of four 64-token rows. For N tokens in one split,
starts run from 0 through N − T − 1 inclusive. Each row takes T + 1 tokens,
with X dropping the last and Y dropping the first. Both are CPU `torch.long`
matrices of shape [batch, time]. Use separate `torch.Generator` instances for
training (seed 42) and validation (43). Move returned tensors with `.to(device)`
if needed later.

### Tokenizer API and files

Import `CharacterTokenizer` or `ByteBPE` from `nanollm.tokenization`.
Call `train(text)` to replace the fitted state, `encode(text)` to get a list
of integer IDs, `decode(ids)` to recover text, and read `vocab_size`.
Save with `tok.save(path)` and restore with `type(tok).load(path)`.
Character encoding rejects unseen code points. Global byte BPE learns ordered
pairs without regex pre-tokenization. It joins bytes before strict UTF-8
decoding. For an incomplete byte sequence, `decode(ids, errors="replace")`
explicitly allows replacement characters. No special tokens are inserted.

The ignored `data/tinyshakespeare/` holds `input.txt`, `manifest.json` and
one directory each for `character` and `bpe`. Each contains versioned
`tokenizer.json`, `stats.json`, `train.u16` and `validation.u16`.
ID files are headerless little-endian unsigned 16-bit integers, two bytes
per token, with a vocabulary limit of 65,536. Loading needs neither pickle
nor NumPy. This educational implementation keeps the corpus in RAM.

## Reproduce Phase 3

Use the existing environment and cached Phase 1 data. For a fresh checkout,
first run the setup and both tokenizer preparation commands above. From
the repository root in PowerShell run

```powershell
$py = '.\.venv\Scripts\python.exe'
foreach ($v in 'baseline','modern') {
    & $py scripts/inspect_model.py --variant $v --counts
    & $py scripts/inspect_model.py --variant $v --preset debug --tokenizer character --batch-size 4 --length 64 --seed 42 --verify --step
}
& $py scripts/inspect_model.py --variant modern --preset nano --tokenizer bpe --batch-size 2 --length 16 --seed 42 --verify
& $py -m unittest discover -s tests -v
```

Each variant uses the same [size presets](configs/presets.toml). The
inspection script defaults to `baseline` for compatibility. Each `--counts`
call constructs six models. With `--verify`, the script checks next-token
loss independently in float64, tests causal masking and prints a digest of
inputs and labels. Verification requires at least two positions. The Debug
commands also perform one in-memory SGD update each. See the
[observations](results/phase3.json) and [parameter accounting](RESEARCH_REPORT.md#phase-3-parameter-counts).

### Architecture choices

| Configuration field | Baseline (default) | Modern |
| --- | --- | --- |
| `position_encoding` | `learned` | `rope` |
| `normalization` | `layernorm` | `rmsnorm` |
| `feedforward` | `gelu` | `swiglu` |

Both variants share the same [Transformer](nanollm/model/transformer.py)
and [decoder block](nanollm/model/block.py). Each residual update stays
at shape [B,T,D]. B is batch size, T is the sequence length and D is width.

```text
Baseline                              Modern
token vectors + learned positions     token vectors
  ↓ embedding dropout                   ↓ embedding dropout

Repeat L times with independent weights
  ↓ LayerNorm                           ↓ RMSNorm
  ↓ project Q, K, V                     ↓ project Q, K, V → rotate Q and K
  ↓ causal attention → project          ↓ causal attention → project
  ↓ add residual                        ↓ add residual
  ↓ LayerNorm → GELU MLP                ↓ RMSNorm → SwiGLU
  ↓ add residual                        ↓ add residual

final LayerNorm                       final RMSNorm
  ↓ tied output projection              ↓ tied output projection
logits [B,T,V] → optional loss        logits [B,T,V] → optional loss
```

- [RoPE](nanollm/model/rope.py) rotates adjacent pairs of coordinates
  in each head after reshaping Q and K. Values stay unchanged. There is
  no learned position table in this mode. The head width must be even.
  `position_offset=p` gives a window positions p through p+T−1, bounded
  by the configured context. This changes position indices only and
  supplies no earlier keys or tokens.
- [RMSNorm](nanollm/model/normalization.py) divides each token vector by
  its root mean square with epsilon inside the square root and applies a
  learned scale. There is no mean subtraction or bias. Both normalization
  sites per block and the final normalization use the same selection.
- [SwiGLU](nanollm/model/feedforward.py) multiplies a SiLU gate by a
  separate value projection at shape [B,T,F] with F = `ffn_hidden_dim`.
  The output projection returns to D before dropout. The extra projection
  increases parameters and compute at fixed F.

### Choosing and saving a configuration

After preparing the character tokenizer, the following example creates a
modern configuration and a second one that changes only its MLP.

```python
from dataclasses import asdict
import json
from nanollm.model import ModelConfig, Transformer
from nanollm.tokenization import CharacterTokenizer

tokenizer = CharacterTokenizer.load("data/tinyshakespeare/character/tokenizer.json")
modern = ModelConfig.from_preset("debug", tokenizer, variant="modern")
gelu_only_change = ModelConfig.from_preset("debug", tokenizer, variant="modern",
                                          feedforward="gelu")
record = json.dumps(asdict(modern), sort_keys=True)
restored = ModelConfig(**json.loads(record))
assert restored == modern
model = Transformer(restored)
```

Any of the three choices can override a named variant. The serialized fields
capture the resolved architecture, including mixed choices. The variant
name is only a shortcut. Both `rope_theta` (default 10000.0) and `norm_eps`
(default 1e-5, matching the original LayerNorm) must be positive and finite.
Reconstruct the configuration before loading a state dictionary. Derived
rotation tables and masks are rebuilt automatically. The original model API
and baseline examples follow below.

## Reproduce Phase 2

Use the saved character and BPE artifacts from [Phase 1](#reproduce-phase-1).
The inspection script reads local files. On a fresh checkout run the two
`prepare` commands above first. From the repository root in PowerShell run

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/inspect_model.py --counts
& $py scripts/inspect_model.py --preset debug --tokenizer character --batch-size 4 --length 64 --seed 42 --step
& $py scripts/inspect_model.py --preset nano --tokenizer bpe --batch-size 2 --length 16 --seed 42
& $py -m unittest discover -s tests -v
```

`--counts` instantiates the six preset and tokenizer combinations.
By default the script runs a single evaluation pass on a batch from the
training split. `--step` runs one backward pass and a single SGD update in
memory, checks the gradients and compares parameters before and after.
The script uses CPU float32 and one compute thread. It saves no weights.
The [research report](RESEARCH_REPORT.md) records the measured results.

### Baseline decoder

Let B denote batch size, T the current length, C the maximum context, D
the model width, H the number of heads, F the MLP width, L the number of
blocks and V the tokenizer vocabulary size. Each head has width Dh = D/H.

```text
input IDs [B,T]                         positions [T]
       |                                     |
learned token vectors [B,T,D]   +   learned absolute vectors [T,D]
                                |
                         embedding dropout
                                |
              +-------------------------------------+
              | x = x + Attention(LayerNorm(x))     |
              | x = x + MLP(LayerNorm(x))           |  repeat L times
              +-------------------------------------+
                                |
                         final LayerNorm
                                |
                     bias-free LM head [V,D]
                                |
                        raw logits [B,T,V]
                                |
                  optional mean cross-entropy
```

- **Configuration.** [ModelConfig](nanollm/model/config.py) combines the
  existing preset with `tokenizer.vocab_size`. The default settings are
  `dropout=0.0`, `bias=True` and `tie_weights=True`. Dimensions must be
  positive integers, H must divide D, and dropout must lie in [0,1).
  The bias flag controls attention, MLP and LayerNorm offsets.
- **Attention.** [CausalSelfAttention](nanollm/model/attention.py) packs
  three projections into [B,T,3D] and separates Q, K and V into [B,H,T,Dh].
  For each head, scores are QKᵀ/√Dh. A lower-triangular boolean buffer
  permits key j for query i exactly when j ≤ i. Future scores become −∞
  before softmax across keys. Dropout acts on the [B,H,T,T] probabilities.
  Multiplying by V gives [B,H,T,Dh]. Transpose and concatenate to [B,T,D],
  project and apply output dropout. The mask moves with the module and is
  sliced to T on each call.
- **Block.** Each [decoder block](nanollm/model/block.py) normalizes before
  each update and adds the result to the original residual stream. The
  [MLP](nanollm/model/feedforward.py) applies D → F → D linear maps with
  GELU between them and dropout afterward. All positions share its weights.
  Only the last axis is transformed, so the MLP cannot mix time steps.
- **Prediction.** The [model](nanollm/model/transformer.py) takes nonempty
  `torch.long` IDs in [0,V) with T ≤ C. Inputs and targets share shape and
  device. Cross-entropy consumes raw [B×T,V] logits and [B×T] labels.
  The batch generator has already shifted Y by one token.
- **Initialization.** Seed PyTorch before constructing the model. Embedding
  and linear weights use a zero-mean normal with standard deviation 0.02.
  The two residual output matrices per block use 0.02/√(2L) to reduce
  update scale with depth. Biases start at zero and LayerNorm scales at one.
  Tying makes the token table and output classifier share one parameter.
  Untying adds V×D independent weights.

### Python interface

Run this example from the repository root after preparing the character data.

```python
from pathlib import Path

import torch
from nanollm.data.batches import batch
from nanollm.data.prepared import load_prepared
from nanollm.model import ModelConfig, Transformer

tokenizer, splits, _ = load_prepared(Path("data/tinyshakespeare"), "character")
x, y = batch(splits["train"], 4, 64, generator=torch.Generator().manual_seed(42))
torch.manual_seed(42)
config = ModelConfig.from_preset("debug", tokenizer)
model = Transformer(config)
result = model(x, targets=y)
logits, loss = result.logits, result.loss
print(model.num_parameters())

model.eval()
with torch.no_grad():
    maps = model(x, return_attentions=True).attentions
```

Without targets, `loss` is `None`. Without a request, `attentions` is
`None`. Requested maps are detached copies of each layer's pre-dropout
probabilities. Their memory cost grows as L×B×H×T². This interface also
applies to the modern decoder. The [inference API](#reproduce-phase-5)
adds a separate cached path.

### Configurable variants

[Presets](configs/presets.toml) supply the dimensions below. All three use
the same decoder block. Head width is derived.

| Preset | d_model | n_layers | n_heads | context_length | ffn_hidden_dim | Head width |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Debug | 64 | 2 | 4 | 64 | 128 | 16 |
| Nano | 128 | 4 | 4 | 128 | 384 | 32 |
| Small | 256 | 6 | 8 | 256 | 768 | 32 |

Start with Debug for hand-checkable shapes. Nano and Small change several
dimensions together. To study the effect of one dimension, hold the others fixed.

## Repository guide

| Path | Purpose |
| --- | --- |
| `configs/` | Model, training and data settings |
| `nanollm/tokenization/`, `nanollm/data/` | Tokenizers, corpus checks, storage and batches |
| `nanollm/model/`, `nanollm/training/` | Configurable decoder, optimizer, validation, logs and checkpoints |
| `nanollm/inference/`, `nanollm/evaluation/` | Generation, sampling, caches, systematic scoring and experiments |
| `scripts/`, `tests/` | Preparation, inspection, training, generation and offline correctness checks |
| `experiments/`, `results/` | Lightweight experiment notes and result tables |
| `notebooks/`, `playground/` | Cloud training guide and the local NanoLLM Lab interface |
| `data/`, `checkpoints/` | Local datasets and model state, ignored except for placeholders |

Keep raw outputs in ignored directories such as `results/raw/`. Review file
sizes before staging summaries or tables. Git ignore rules match paths, not sizes.

Read [Interview prep](INTERVIEW_PREP.md) for a worked example,
[Research report](RESEARCH_REPORT.md) for the saved comparisons and
[Development rules](AGENTS.md) for phase boundaries.
