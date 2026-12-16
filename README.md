# NanoLLM

NanoLLM is a project for learning how to build and study a decoder-only language
model from PyTorch primitives. The goal is to explain each computation, predict
its tensor shape and test it before using it in an experiment.

**Phase 1 · Data and tokenization.** The CPU pipeline prepares Tiny Shakespeare,
fits two tokenizers and samples next-token examples. Model layers, training,
inference and a user interface remain outside this phase.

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
NanoLLM declares no runtime dependencies. The separate CPU installation and
`--no-deps` keep control of the PyTorch build.

The final check leaves the checkout temporarily and uses isolated Python mode
to ensure the editable install provides the import. The tests check tensors
(arrays of numbers), automatic differentiation (computing derivatives) and a
single optimizer step (changing a parameter using its derivative).
See [Progress](PROGRESS.md) for the observed package versions.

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

## Planned architecture

The model will estimate the probability of a sequence by predicting one token
at a time, conditioned on the preceding tokens. A decoder-only stack fits this
objective because every position can predict its successor from a visible prefix.

1. **Represent text.** Use characters for transparent examples or
   byte-pair encoding (BPE), which learns merges of frequent
   adjacent symbols. The selected tokenizer will supply vocabulary size `V`,
   including any special tokens. It determines both embedding rows and output
   classes. The model presets deliberately omit it.
2. **Embed tokens.** For batch size `B`, sequence length `T` and width `D`,
   look up integer IDs of shape `[B, T]` in a learned table `[V, D]` to obtain
   `[B, T, D]`. Each decoder block preserves this shape.
3. **Mix positions.** Apply RMSNorm before causal multi-head self-attention.
   Split queries, keys and values into `H` heads of width `D/H`. Rotary position
   embeddings (RoPE) rotate query and key coordinate pairs by position so that
   their dot products encode relative offsets. Mask future keys before softmax
   to prevent a prediction from seeing its target. Combine and project the
   heads back to width `D`, then add the input as a residual.
4. **Mix features.** Apply a second RMSNorm before a SwiGLU feedforward network.
   At each position, multiply a SiLU-activated projection by a second projection,
   both of width `ffn_hidden_dim`. Project back to `D` and add the residual.
   These two residual paths let each block refine a shared representation.
5. **Predict the next token.** After the last block, apply final RMSNorm and a
   linear language modeling head. Its logits have shape `[B, T, V]`. Compare
   them against one-position-shifted target IDs using cross-entropy.
6. **Generate later.** Sample from the last position. Temperature rescales logits,
   top-k limits the candidate count and top-p keeps a high-probability prefix
   whose cumulative mass reaches the threshold. A per-layer key/value (KV)
   cache will reuse earlier keys and values during decoding at a memory cost.

### Configurable variants

[Presets](configs/presets.toml) are provisional design inputs. The head width
is derived. The same planned block design applies to all three variants.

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
| `configs/` | Model presets and Phase 1 data settings |
| `nanollm/tokenization/`, `nanollm/data/` | Tokenizers, corpus checks, storage and batches |
| `nanollm/model/`, `nanollm/training/` | Planned decoder components and optimization |
| `nanollm/inference/`, `nanollm/evaluation/` | Planned generation and measurement |
| `scripts/`, `tests/` | Data commands and offline correctness checks |
| `experiments/`, `results/` | Lightweight experiment notes and result tables |
| `notebooks/`, `playground/` | Exploratory work |
| `data/`, `checkpoints/` | Local datasets and model state, ignored except for placeholders |

Keep raw outputs in ignored directories such as `results/raw/`. Review file
sizes before staging summaries or tables. Git ignore rules match paths, not sizes.

Read [Interview prep](INTERVIEW_PREP.md) for a worked example,
[Research report](RESEARCH_REPORT.md) for the proposed comparisons and
[Development rules](AGENTS.md) for phase boundaries.
