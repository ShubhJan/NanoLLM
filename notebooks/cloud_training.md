# Phase 4 on a Colab or Kaggle notebook

This is an optional single-GPU workflow. Only CPU training has been verified.
Use a private session with a CUDA GPU, Python 3.11 or later and a compatible
PyTorch installation. Check costs and storage permissions before starting.

## Bring the current source

From PowerShell in NanoLLM, make a source-only ZIP if the working tree contains
changes that aren't in a repository you can clone. Inspect the list before
manually uploading the archive to a private notebook.

```powershell
@'
from pathlib import Path
from zipfile import ZipFile
files = [Path("pyproject.toml"), Path("README.md")]
for folder, pattern in (("configs","*.toml"), ("nanollm","*.py"), ("scripts","*.py")):
    files.extend(Path(folder).rglob(pattern))
with ZipFile("nanollm-source.zip", "x") as archive:
    for path in sorted(files):
        print(path)
        archive.write(path)
'@ | .\.venv\Scripts\python.exe -
```

In a writable notebook directory, use a Python cell. Set `source` to the
uploaded file's actual path if the notebook stores it elsewhere. Extract
only your own archive into a fresh directory. Alternatively, clone an
authorized revision containing Phase 4 and change to its root.

```python
from pathlib import Path
from zipfile import ZipFile
source = Path("nanollm-source.zip")
Path("NanoLLM").mkdir()
with ZipFile(source) as archive:
    archive.extractall("NanoLLM")
%cd NanoLLM
```

## Verify the runtime before installing NanoLLM

```python
import sys, torch
print(sys.version, torch.__version__, torch.version.cuda, torch.cuda.is_available())
assert sys.version_info >= (3, 11)
assert torch.cuda.is_available(), "Select a CUDA-enabled runtime before continuing"
print(torch.cuda.get_device_name(0), torch.ones(1, device="cuda").item())
%pip install --no-deps -e .
```

Use the runtime's existing PyTorch. Skip the Windows CPU wheel command.
The following cell uses the kernel interpreter and stops on failed commands.
Dataset acquisition needs outbound access to the pinned Tiny Shakespeare
source. The preparation script verifies the raw checksum, splits 90/10 and
fits 512-ID BPE on the first 65,536 bytes of training text.

```python
import subprocess
def run(*args):
    subprocess.run([sys.executable, *args], check=True)
run("scripts/prepare.py", "download")
run("scripts/prepare.py", "prepare", "bpe")
run("scripts/prepare.py", "inspect", "bpe")
run("scripts/train.py", "--preset", "cloud_nano", "--device", "cuda",
    "--run-id", "nano42", "--stop-after", "50")
```

Inspect memory and timing before continuing. This first segment keeps
the planned 5,000 updates. The equivalent shell commands for continuing
Nano or starting a separate 10,000-step Small run are below. In a notebook
use `run("scripts/train.py", "--resume", "checkpoints/nano42/latest.pt")`
or the corresponding separate arguments for Small. For short sessions,
use a later absolute `--stop-after` or a per-invocation `--wall-time-seconds`.

```bash
python scripts/train.py --resume checkpoints/nano42/latest.pt
python scripts/train.py --preset cloud_small --device cuda --run-id small42
```

## Preserve a completed segment

Before the session ends, set `destination` to a writable directory on
your mounted private persistent storage. With notebook output storage,
use a writable output path and save or download the archive to persistent
storage before the session is discarded. Keep each segment under a new name.
The archive contains the two checkpoints, the actual tokenizer and fitting
metadata, the dataset manifest, configuration, environment, metrics and
summary. Raw text and token streams can be regenerated.

```python
from pathlib import Path
import json
from zipfile import ZipFile, ZIP_STORED
run_id = "nano42"  # or "small42"
destination = Path("/path/to/your/persistent/directory")
assert destination.is_dir()
logs = Path("results/runs") / run_id
weights = Path("checkpoints") / run_id
data = Path("data/tinyshakespeare")
summary = json.loads((logs / "summary.json").read_bytes())
bundle = destination / f"{run_id}-step{summary['completed_steps']}.zip"
with ZipFile(bundle, "x", compression=ZIP_STORED) as archive:
    for path in [weights / "latest.pt", weights / "best.pt", data / "manifest.json",
                 data / "bpe/tokenizer.json", data / "bpe/stats.json", *logs.glob("*.json"),
                 logs / "metrics.csv"]:
        archive.write(path)
print(bundle, bundle.stat().st_size)
```

A notebook filesystem may be temporary. Repeat this export after each
pause. For a new session, restore the same source, repeat preparation and
copy the saved run directories back to the same relative paths. Keep the
tokenizer checksum identical. Source archives have no Git history, so keep
the original source ZIP alongside the run if the recorded Git fields are null.

## Return to Windows

Download your private ZIP. Extract it into a separate directory to avoid
overwriting existing data. From the local repository root, for the first
Nano segment, run the following in PowerShell. Adjust the filename and ID
for other segments and use a clean destination for each import.

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\nano42-step50.zip" -DestinationPath .\artifacts\nano42-step50
$copy = '.\artifacts\nano42-step50'
$py = '.\.venv\Scripts\python.exe'
& $py scripts/prepare.py prepare bpe
$expected = (Get-Content -Raw "$copy\results\runs\nano42\config.json" | ConvertFrom-Json).tokenizer_sha256
if ((Get-FileHash data/tinyshakespeare/bpe/tokenizer.json).Hash -ne $expected) { throw 'Tokenizer mismatch' }
if ((Test-Path checkpoints/nano42) -or (Test-Path results/runs/nano42)) { throw 'Run ID in use' }
New-Item -ItemType Directory -Force results/runs | Out-Null
Copy-Item -Recurse "$copy\checkpoints\nano42" checkpoints/
Copy-Item -Recurse "$copy\results\runs\nano42" results/runs/
& $py -c "from nanollm.training.checkpoint import load_checkpoint; from pathlib import Path; print(load_checkpoint(Path('checkpoints/nano42/latest.pt'))['completed_steps'])"
```

To continue an incomplete run locally for one more update, use
`& $py scripts/train.py --resume checkpoints/nano42/latest.pt --device cpu --stop-after 51`
from step 50. Large presets can be slow on CPU. The loader verifies model,
tokenizer, corpus and split identity. Switching devices or software versions
can change numerical results and dropout streams.
