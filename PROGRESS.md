# NanoLLM progress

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
  [commands](README.md#reproduce-phase-1) and [exercises](INTERVIEW_PREP.md).
- [x] Owner reviewed and approved Phase 1.

The checksum test initially replaced an all-zero fixture with zeros.
Flipping one bit now guarantees corruption. The optional NumPy import
warning persists without affecting these operations. The dataset license
for this compilation remains unverified. The current BPE is global and
in-memory, and the fitting prefix may bias merges. No model has been
implemented or evaluated.

## Phase 0.5 · CPU environment

The [Windows setup commands](README.md#set-up-and-verify-the-cpu-environment)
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
| Python | CPython 3.12.10 x64 at `C:\Users\User\AppData\Local\Programs\Python\Python312\python.exe` |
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
