# NanoLLM progress

## Phase 9 · Release preparation · 18 December 2026

The owner approved Phases 0–8. This audit covers a local 0.1.0 release
candidate. No training was resumed and no original experiment was replaced.

### Phase 9 acceptance criteria

- [x] Run the original 173 tests. Add four inference export, integrity
  and compatibility checks. All [177 tests](results/phase9/tests.json) passed.
- [x] Include presets in wheels, guard source provenance, improve missing
  artifact messages and separate replay output from research records.
- [x] Install outside the checkout on Windows CPU. Verify wheel imports,
  TOML loading, the offline suite without Streamlit, 12 CLI help screens,
  five failure paths and an optional Lab install without weights.
- [x] Recalculate the advertised measurements from saved records. Generate
  with all eight checkpoints. Replay 18 domain samples and check both
  domain models across all five Lab views.
- [x] Export three Git-ignored inference bundles and reproduce saved
  continuations in isolation. Keep training checkpoints for resume.
- [x] Update the landing page, capture four actual Lab screenshots and
  write a [learning roadmap](INTERVIEW_PREP.md), [reproduction guide](REPRODUCING.md),
  [attribution](ATTRIBUTION.md) and [release notes](RELEASE_NOTES.md).
- [x] Prepare a read-only CPU CI workflow and check the YAML and smoke
  assertions locally. No GitHub-hosted run has occurred.
- [ ] Owner review of Phase 9, licensing, publication scope and history.

The earlier environment table now omits a Windows profile path present
in local Git history from `c23d4e6`. This is a documentation privacy
redaction. History and research records remain unchanged. Inspect history
before any public push. Linux and CUDA execution remain unverified.
No release, commit, tag or upload was made in this phase.

## Phase 8 · Domain models · 18 December 2026

The owner approved Phase 7. Work remains in Build Mode. The existing
Python 3.12.10, PyTorch 2.14.1+cpu and Streamlit 1.68.0 environment was
reused. No dependencies were added. All 154 prior tests passed before
changes. See the [commands](REPRODUCING.md#reproduce-phase-8) and
[measurements and sample records](RESEARCH_REPORT.md#phase-8-measurements).

### Phase 8 acceptance criteria

- [x] Support named datasets and preserve the original Tiny Shakespeare
  manifest, split, paths and unmodified legacy checkpoints.
- [x] Verify ten Gutenberg editions. Assign eight complete works to train
  and two to validation. Preserve per-edition checksums and source records.
- [x] Pin TinyStories and read 6,900,000 bytes over two bounded ranges.
  Retain 5,000 training and 500 validation documents. No exact collisions.
- [x] Verify separate training-only 512-ID BPE vocabularies. Repeat both
  fits and check rule order, Unicode, serialization and every saved ID.
- [x] Run Eldritch from scratch within the approximate 15-minute budget.
  Stop at update 2,990 with best step 2,750, final sampled loss 3.10629.
- [x] Run Storyteller independently under the same limit. Stop at update
  3,085 with best step 3,085 and final sampled loss 2.07803.
- [x] Evaluate best and latest for each domain. Save nine unedited samples
  per model and reproduce 1,728 generated IDs. Verify both CLI samples.
- [x] Register the actual file hashes. Verify the six Shakespeare models
  and exercise all five Lab views for each new model with Streamlit AppTest.
  Each tested Lab output matched all 96 expected IDs and decoded text.
- [x] Pass [173 tests](results/phase8/tests.json), including
  [19 new offline checks](tests/test_domains.py). Verify existing artifact
  hashes, Git exclusions and package consistency.
- [x] Owner review of Phase 8.

**Remaining limits.** Both runs have status `budget`. Their 4,000-step
schedules are incomplete and resumable from the local `latest.pt` files.
No extra budget was spent resuming them. Small corpora, training prefix
bias, offensive historical language, repetition, invented words, weak
continuity and possible memorization limit interpretation. The author
expansion and shared conditioning model remain future work.

## Phase 7 · NanoLLM Lab · 18 December 2026

The owner approved Phase 6. The [local app](REPRODUCING.md#launch-nanollm-lab)
uses the existing CPU inference, tokenization and sampling functions.
The optional Streamlit 1.68.0 install followed a pip dry run in the existing
Python 3.12.10 environment. PyTorch stayed at 2.14.1+cpu. `pip check`
passed. NumPy 2.5.5 arrived with the UI dependencies.

### Phase 7 acceptance criteria

- [x] Launch on `127.0.0.1:8501`. Verify HTTP health and inspect all five
  views in headless Microsoft Edge. Check the narrow 390-pixel generation
  layout and wrap the navigation to keep all views reachable.
- [x] Discover six reviewed checkpoint and tokenizer pairs. Verify hashes
  on reruns and cache loaded evaluation models. No arbitrary file picker.
- [x] Reproduce all 128 IDs and exact continuation for the saved Nano
  `KING:` sample at temperature 0.8 and seed 42. In Streamlit AppTest,
  switch through all six models and generate eight greedy tokens from
  `ROMEO:` on each with the cache off. Verify disabled sampling controls,
  the empty prompt error and rejection of emoji by the character model.
- [x] Compare the two saved tokenizers. Confirm `To be, or not to be`
  takes 19 character tokens or eight BPE tokens. Inspect the first merge,
  Hindi and emoji byte fragments and the unknown-character message.
- [x] Check the eight-by-eight causal attention display, switch to layer 2
  and head 3 on Phase 4 Debug, and inspect three next-token distributions.
- [x] Render recorded curves, comparisons, efficiency, KV-cache trials
  and test provenance. Distinguish best and final checkpoint scores.
- [x] Pass [154 automated tests](results/phase7/tests.json), including
  138 earlier tests and 16 new [playground tests](tests/test_playground.py).
  Correct a mock vocabulary size omission found in the first suite run.
  Verify previous results, datasets and checkpoint hashes are unchanged.
- [x] Owner review of Phase 7.

**Limits.** The app requires matching local artifacts for model views.
Generation is synchronous and capped at 256 new tokens. The attention
view accepts 20 tokens at most. CPU performance varies and CUDA remains
unverified. The dropdown shows only the reviewed best snapshots. The
test status is a recorded result. No additional training or data acquisition.

## Phase 6 · Evaluation and experiments · 18 December 2026

The owner approved Phase 5. Before changes, `pip check` and all 125 tests
passed under Python 3.12.10 and torch 2.14.1+cpu. Both prepared tokenizers,
the split checksums and the existing model snapshots verified. Windows
reported 4.70 GiB available RAM and 18 logical CPUs. The existing environment
was reused. All training and measurement took place on the local CPU.

### Phase 6 acceptance criteria

- [x] Score validation targets exactly once with overlap masking. Check
  reachable coverage, token-weighted loss, perplexity and BPB against
  deterministic fixtures. Verify identical raw suffix hashes across the
  [five final checkpoints](results/phase6/validation.json).
- [x] Pilot Nano with batches 4, 8 and 16. The last had the highest measured
  throughput. Train [Nano BPE](results/runs/phase6-nano-bpe/summary.json)
  for 4,000 updates, 8,192,000 training targets and 466.44 trainer seconds
  within the 900-second budget. The best sampled checkpoint was step 3,750.
  Best and final systematic validation scores were 2.19091 and 2.19575 BPB.
- [x] Run fresh baseline and modern Debug character models, a narrower
  modern model with 192 fewer parameters than baseline, and a modern Debug
  BPE model. Each completed 1,000 updates. Verify identical character
  validation batches and [replay target byte counts](results/phase6/accounting.json).
- [x] Save and reproduce [nine unedited Nano outputs](results/phase6/nano-samples.json)
  and all 1,152 generated token IDs. Reload both checkpoints for each of
  the five runs, including AdamW state and the stored schedule position.
- [x] Measure prefill, first-token time, median and p95 latency, throughput
  and KV storage on three models at two lengths. Verify 240 timed trials.
  Cached baseline was slower at 160 tokens. Report all configurations.
- [x] Generate [five SVG charts](results/phase6/charts/) from measured data
  with the standard library. Record the [commands](REPRODUCING.md#reproduce-phase-6),
  [methods and limitations](RESEARCH_REPORT.md) and [backlog](INTERVIEW_PREP.md).
- [x] Pass 138 tests, including 125 existing, six systematic evaluation,
  six experiment and benchmark checks and one original-schema resume check.
  Verify unchanged hashes for prior results, data and checkpoints.
- [x] Owner review of Phase 6.

**Remaining limits.** One training seed and one chronological validation
split. No independent test set. Equal target counts did not imply equal
text exposure. CPU timings varied across trials. CUDA remains unverified
and the optional NumPy warning persists. No new dataset or playground work.

## Phase 5 · Generation and KV caching · 18 December 2026

The owner approved Phase 4. The existing editable environment passed
`pip check` and all 100 prior tests with Python 3.12.10 and PyTorch
2.14.1+cpu. Both saved checkpoints matched the character tokenizer.
The experiment used `checkpoints/phase4-local-debug/best.pt` at step 1,000.
No new training, dependency installation or dataset preparation was needed.

### Phase 5 acceptance criteria

- [x] Reconstruct the saved model with restricted loading, strict weight
  checks, restored weight sharing, tokenizer SHA-256 and vocabulary checks.
  Verify CLI output from an isolated directory with just the two artifacts.
- [x] Support greedy and seeded temperature, top-k and top-p sampling.
  Preserve the full original prompt, generated IDs, continuation, optional
  stop strings and final-policy token probabilities.
- [x] Keep an uncached reference and a separate evaluation-only cached
  method for both architecture families. Test learned offsets, rotary
  keys, values, rectangular masks, chunked updates and training gradients.
- [x] Rebuild the entire retained context when the 64-position window
  shifts. Greedy IDs agreed on all six prompt and length combinations
  in every warmup and timed trial. Maximum absolute last-logit difference
  through the first shift was 3.34 × 10⁻⁶.
- [x] Save [nine actual generations](results/phase5/generations.json) of
  200 characters each and [CPU measurements](results/phase5/measurements.json).
  The one-thread medians favored caching in all three short cases.
  Long results were mixed, with 140 or 141 full rebuilds per request.
- [x] Pass 125 offline tests, comprising 100 earlier tests, 8 sampling,
  7 cache, 7 generation and 3 loader checks.
- [x] Record [commands](REPRODUCING.md#reproduce-phase-5),
  [findings](RESEARCH_REPORT.md#phase-5-cpu-measurements) and
  [exercises](INTERVIEW_PREP.md). Conceptual review remains deferred.
- [x] Owner reviewed and approved Phase 5.

**Limits.** One prompt per generation call. CPU was the only verified
device. The real model uses character tokens. BPE and the baseline use
offline fixtures for inference checks. The output repeats words and
contains invented spellings and incomplete phrases. This preliminary
timing study is specific to one checkpoint and machine. The existing
optional NumPy warning persists. Phase 5 stops here.

## Phase 4 · Training infrastructure and first run · 18 December 2026

The owner approved Phase 3 and deferred conceptual review until after the
MVP. The prior model, tests, inspection script, observations and documentation
were present as uncommitted work above `c23d4e6`. All 76 existing tests
and `pip check` passed before implementation. The editable Python 3.12.10
environment uses torch 2.14.1+cpu. The Intel Core Ultra 5 125H exposed
18 logical processors. Windows reported 4.68 GiB available out of 15.61 GiB.
Both cached tokenizer pipelines passed verification without downloads,
refitting or new installations.

### Phase 4 acceptance criteria

- [x] Validate three TOML presets and CLI overrides, including the context
  limit and explicit CUDA availability check. Keep the model presets intact.
- [x] Train from random initialization in FP32 with AdamW, one-based warmup
  and cosine decay, finite checks and global L2 clipping. Use independent
  train and validation generators and repeat the same held-out windows.
- [x] Save versioned model, optimizer, scheduler, random states, config,
  checksums and log history. Use atomic writes and restricted CPU loading.
  Keep both binary checkpoints outside Git and allow four small reports.
- [x] Pass 100 offline tests, including all 76 earlier cases, 4 configuration
  and schedule cases, 8 training and evaluation cases and 12 run and
  recovery cases. Uninterrupted and resumed CPU fixtures agreed exactly
  with dropout 0 and 0.25. The first suite run exposed a test comparison
  of a string with a numerical helper. Ordinary equality now checks the
  scheduler metadata separately.
- [x] Run a 50-update pilot and resume the original 1,000-update plan
  within the ten-minute budget. The modern Debug character model had
  87,552 parameters. All 26 trainable tensors changed and remained finite.
- [x] Verify both final checkpoints against independently recomputed
  validation loss and compare all 41 logged rows against saved history.
  A recovery test simulates a stop between the final latest and best
  writes. Reopening the real run preserved both checkpoint hashes and
  all four report hashes.
- [x] Check 30 Git exclusions, verify the index has no staged changes and
  review eligible files for large outputs and common credential patterns.
- [x] Provide [local commands](REPRODUCING.md#reproduce-phase-4), a
  [cloud guide](notebooks/cloud_training.md), [results and caveats](RESEARCH_REPORT.md)
  and [practical exercises](INTERVIEW_PREP.md).
- [x] Owner reviewed and approved Phase 4.

The [run summary](results/runs/phase4-local-debug/summary.json) reports
512,000 training targets in 38.861 active seconds, 13,175 targets/s,
53.414 seconds of trainer wall time across both invocations and peak process
memory of 282.35 MiB. Sampled validation loss fell from 4.2213 to 2.0745
nats per character and perplexity from 68.1195 to 7.9605. Step 1,000
was best. `checkpoints/phase4-local-debug/best.pt` and `latest.pt` each
occupied 1,109,993 bytes. No extra update occurred on a completed resume.

**Limits.** One seed, 8,192 sampled validation targets per check and no
independent test set. The cloud presets have no measured results. CUDA
execution remains unverified and the existing optional NumPy warning
persists. Timing excludes interpreter startup and final checkpoint writes.
No generation, KV caching or later-phase work was started.

## Phase 3 · Modern decoder · 18 December 2026

The owner approved Phase 2. Its implementation was present as local,
uncommitted work on top of `c23d4e6`. The existing Python 3.12.10 environment
with torch 2.14.1+cpu and editable NanoLLM passed `pip check` and all 52
prior tests. No dependency or prepared-data changes were needed.

### Phase 3 acceptance criteria

- [x] Keep the default baseline and original preset dimensions. Before and
  after fingerprints matched for seeded tied/biased and untied/bias-free
  Phase 2 fixtures, including the state tensors and logits.
- [x] Enable three independent choices. Test all eight combinations and
  reconstruction from resolved JSON configuration and model state.
- [x] Verify RMSNorm against a hand calculation and PyTorch, check rotary
  pair geometry and offsets, and verify the gated MLP and its gradients.
- [x] Instantiate 12 size, tokenizer and variant combinations. All unique
  trainable counts agreed with the independent formulas.
- [x] Verify label alignment, attention masks and unchanged earlier logits
  on both Debug character models and the modern Nano BPE model.
- [x] Run a single SGD check on each Debug model with identical X and Y.
  All 28 baseline and 26 modern parameter tensors had finite gradients
  and changed. Nano ran forward only.
- [x] Pass all 76 tests, including 52 prior tests, 5 RMSNorm, 6 RoPE,
  4 SwiGLU and 9 architecture tests.
- [x] Record [commands](REPRODUCING.md#reproduce-phase-3), [measurements](results/phase3.json),
  [method and limits](RESEARCH_REPORT.md#phase-3-parameter-counts) and
  [learning exercises](INTERVIEW_PREP.md).
- [x] Owner reviewed and approved Phase 3.

Only CPU execution was verified. The existing optional NumPy warning
persists. Context windows including their offsets must fit the configured
length. Preserving F gives SwiGLU extra parameters and compute. No full
training experiment, generation, KV cache or benchmark was implemented.

## Phase 2 · GPT-style baseline · 18 December 2026

Started from the clean Phase 1 commit `c23d4e6`. The project environment
passed `pip check` and all 32 existing tests before implementation.
Python 3.12.10 and PyTorch 2.14.1+cpu were reused without installations,
downloads or tokenizer changes. The owner deferred conceptual quizzes
and the [learning backlog](INTERVIEW_PREP.md) is available for later review.

### Implementation and verification

- Kept all preset dimensions. The saved tokenizer determines vocabulary
  size. Biases and shared embedding weights default on, dropout defaults
  to zero for the reproducible baseline.
- Implemented learned positions, explicit masked attention, pre-LayerNorm
  residual blocks, a GELU MLP, final LayerNorm and a bias-free output head.
  Cross-entropy uses all supplied next-token labels once.
- Reused cached training IDs with independent model and batch seeds of 42.
  On CPU float32, Debug with characters produced [4,64,65] logits and
  loss 4.18340063. All 28 trainable parameter tensors had finite gradients
  and changed after one in-memory SGD update. Nano with BPE produced
  [2,16,512] logits and loss 6.28325748 without an optimizer step.
- The [research report](RESEARCH_REPORT.md) records parameter counts and
  independent checks. See [the exact commands](REPRODUCING.md#reproduce-phase-2).

### Phase 2 acceptance criteria

- [x] Validate preset dimensions, options, vocabulary and input tensors.
- [x] Verify attention against a hand calculation and a PyTorch test oracle.
- [x] Verify causal masking, zero future probabilities and unchanged prefix
  logits on fixtures and both real batches.
- [x] Verify variable lengths, optional detached attention maps, residuals,
  gradients, loss alignment, parameter identity and state dictionary reload.
- [x] Confirm all six default model sizes and run both integration checks.
- [x] Pass 52 automated tests, including all 32 existing cases and 20 new
  cases (3 configuration, 6 attention and 11 decoder).
- [x] Owner reviewed and approved Phase 2.

The pre-existing optional NumPy warning remains. Only CPU execution was
verified. Explicit attention requires quadratic score storage. Phase 2
ended without training, generation, KV caching or a checkpoint.

## Phase 1 · Data and tokenization · 17 December 2026

The owner approved Phases 0 and 0.5 and completed the Phase 0 conceptual
quiz. The existing editable installation passed all seven baseline tests
and `pip check`. Windows reported 4.06 GiB available RAM during inspection.
No dependencies were added.

### Acceptance criteria

- [x] Verify the pinned Tiny Shakespeare bytes, cache and chronological
  90/10 split. Validation contained no unseen characters.
- [x] Fit sorted characters on training text and byte BPE on its first
  65,536 bytes. Preserve ordered merges and fit metadata in versioned JSON.
- [x] Encode each complete split separately, save uint16 IDs and verify
  exact reload as torch.long. Repeating both fits matched all saved IDs.
- [x] Demonstrate X and Y as CPU int64 [4, 64] tensors with independent
  train and validation seeds 42 and 43 for both tokenizers.
- [x] Run 32 offline tests successfully. Seven baseline, thirteen tokenizer,
  seven corpus and storage, and five batch checks passed.
- [x] Record [measurements](results/phase1.json), [methodology](RESEARCH_REPORT.md),
  [commands](REPRODUCING.md#reproduce-phase-1) and [exercises](INTERVIEW_PREP.md).
- [x] Owner reviewed and approved Phase 1.

The checksum test initially replaced an all-zero fixture with zeros.
Flipping one bit now guarantees corruption. The optional NumPy import
warning persists without affecting these operations. The dataset license
for this compilation remains unverified. The current BPE is global and
in-memory, and the fitting prefix may bias merges. Phase 1 ended before
model implementation.

## Phase 0.5 · CPU environment

The [Windows setup commands](REPRODUCING.md#set-up-and-verify-the-cpu-environment)
use Python 3.12 and the official CPU index. The local VS Code default points
to `.venv/Scripts/python.exe`. Editor settings stay outside Git.
The [worked examples](INTERVIEW_PREP.md) explain the expected values in the
smoke tests. No random inputs or training data are involved.

### Verified on 16 December 2026

Python 3.12.10 in the local virtual environment reported these versions
through `pip list`. The index may resolve different indirect versions later.

| Packages | Installed versions |
| --- | --- |
| Project | nanollm 0.0.0 (editable) |
| Runtime | torch 2.14.1+cpu |
| Tooling | pip 25.0.1, setuptools 78.1.0 |
| Dependencies | filelock 4.6.1, fsspec 2026.9.0, Jinja2 3.1.6, MarkupSafe 3.0.3 |
| Dependencies | mpmath 1.3.0, networkx 3.7, sympy 1.14.0, typing_extensions 4.16.0 |

- All seven tests passed (five CPU checks and two scaffold checks).
  PyTorch reported 14 CPU threads and CUDA availability was false.
- Addition gave [5, 7, 9] with dtype int64. Matrix multiplication gave a
  float32 column with entries −1 and 2. Autograd gave 6 for the derivative
  of x² at 3. SGD changed the weight from 3 to 2 and reduced the scalar loss.
- `pip check` found no broken requirements. Isolated Python launched from
  the parent directory imported PyTorch and all seven NanoLLM packages.
  The NanoLLM path resolved to the checkout.
- PyTorch warned that NumPy was absent. NumPy conversion is unavailable.
  The tested tensor operations ran successfully without that optional library.

## Phase 0 · Approved by owner

## Completed work

- Inspected the empty project directory and system before creating files.
  No enclosing Git repository or unrelated work was present.
- Initialized a local repository on `main`. The sandbox initially owned the
  new Git metadata, causing Git's ownership check to fail. After verifying the
  repository was empty, recreated that metadata under the project owner and
  verified normal Git status there. Global Git settings were left unchanged.
- Added Python package placeholders, directory markers, packaging metadata,
  ignore rules, three provisional presets and standard-library scaffold tests.
- Documented the planned architecture, study design, introductory shape
  exercises and development rules. No model components were implemented.

## Phase 0 environment before setup

Values for available memory and disk space reflect the inspection time.

| Item | Observation |
| --- | --- |
| OS | Windows 11 Home Single Language, build 26300, x64 |
| CPU | Intel Core Ultra 5 125H, 14 physical cores, 18 logical processors |
| Memory | 16.00 GiB installed, 15.61 GiB visible to Windows, 2.76 GiB available at the Win32 memory check |
| Graphics | Intel Arc Graphics, driver 32.0.101.8801. Microsoft Basic Render Driver is a software adapter. |
| Video memory | DXGI reported 128 MiB dedicated for Intel Arc. Shared memory is separate. The inconsistent general WMI adapter RAM field was excluded. |
| NVIDIA and CUDA | No NVIDIA GPU or driver detected. Neither `nvidia-smi` nor `nvcc` found on PATH. No local CUDA device identified. |
| Project storage | D drive, 167.02 GiB free of 250.00 GiB |
| Python | CPython 3.12.10 x64 (local profile path redacted in Phase 9) |
| Environment | Base interpreter, no active virtual environment or Conda prefix, no pre-existing project environment |
| Tools | pip 25.0.1, Git 2.56.1.windows.2 |
| PyTorch | No `torch` module or distribution in this interpreter. Version, device enumeration, `torch.cuda.is_available()` and tensor operation unavailable. Intel XPU support untested. |

The initial sandbox denied Windows CIM access. Read-only checks under the
owner account confirmed the hardware and interpreter. The video memory figure
uses the [DXGI dedicated field](https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ns-dxgi-dxgi_adapter_desc).
It does not predict the usable memory of a future PyTorch workload.

## Phase 0 verification

- `python -B -m unittest discover -s tests -v` passed both scaffold tests.
  All seven packages imported from the checkout. All presets have positive
  dimensions, evenly split heads and even head widths for full-head RoPE.
- Parsed both TOML files and checked all 15 requested dimension values.
  No wheel was built. The configured setuptools build backend is absent from
  the base interpreter and is unnecessary for these source checks.
- Checked 31 representative paths with Git. All 21 expected exclusions and
  10 expected inclusions matched.
- Skipped the conditional PyTorch check because PyTorch is absent. No model
  or tokenizer tests exist. No benchmarks were run.

## Recommendations for later experiments

**Local Windows development.** Start on CPU with Debug, FP32, batch size 1
and up to 64 tokens. Recheck available RAM before increasing the batch size.
Keep data loading single-process initially.

**Cloud training.** Consider an x86-64 Linux host with Python 3.12 and one
NVIDIA GPU such as an L4. Verify the host driver supports CUDA 12.6 before
using this example. Start with Nano, FP32, batch size 1 and context length 128.
Measure peak memory and throughput before scaling to Small or changing precision.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0), torch.tensor([1, 2], device='cuda').sum().item())"
```

The example version is pinned for repeatability. See the official
[PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/),
[CPU wheels](https://download.pytorch.org/whl/cpu/torch/) and
[CUDA 12.6 wheels](https://download.pytorch.org/whl/cu126/torch/).
No vision or audio package is required for this plan.

## Phase 0 acceptance criteria

- [x] Record hardware, storage, software and unavailable checks.
- [x] Initialize local Git on main with no remote, staging or commit.
- [x] Provide the requested directories, package imports, metadata and ignore rules.
- [x] Document the decoder design and three presets with tokenizer-defined vocabulary.
- [x] Create all five requested documents and record verification outcomes.
- [x] Respect the Phase 0 boundary with no installs, dataset or weight downloads.
- [x] Owner review and acceptance.

## Pending decisions

Await explicit permission before any commit or a new phase. Future decisions
include model experiment budgets, seeds, evaluation controls and hardware.
