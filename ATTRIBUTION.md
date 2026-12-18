# NanoLLM attribution and distribution review

The repository contains code, documentation, small experimental records,
generated examples and screenshots. Acquisition scripts fetch data separately.
The local inference bundles and training checkpoints are excluded from Git.
The owner has yet to select a license for the project.

## Sources

### Tiny Shakespeare

William Shakespeare, text compiled in Andrej Karpathy's
[char-rnn data directory](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
The [raw download](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
used here contains 1,115,394 bytes. Its SHA-256 is
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
The URL follows a branch. Check the digest when reproducing the experiment.
We could not confirm a separate grant covering this exact compilation.
Review its edition and compilation rights before redistributing it.

### Project Gutenberg

Ten English editions credited to [H. P. Lovecraft](https://www.gutenberg.org/ebooks/author/34724)
provided the Eldritch corpus. The [edition table](RESEARCH_REPORT.md#eldritch-corpus)
and [preparation record](results/phase8/lovecraft-data.json) identify the works,
source URLs, versions, digests and splits. Eight works went into training
and two into validation. The catalog entries for these editions identify
them as public domain in the USA. Check local rights separately, along
with the [Project Gutenberg license and trademark terms](https://www.gutenberg.org/policy/license.html)
for any proposed distribution. Historical prejudices can appear in both the
texts and generated continuations.

### TinyStories

Ronen Eldan and Yuanzhi Li, [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories).
NanoLLM uses complete synthetic stories from prefixes of the original train
and validation files at a [pinned revision](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64).
The [preparation record](results/phase8/tinystories-data.json) describes
the 5,000 training and 500 validation stories and their checksums.

The dataset card lists [CDLA-Sharing 1.0](https://cdla.dev/sharing-1-0/).
Before sharing data or modifications, review its conditions for attribution,
notice, changes and downstream licensing. Its definition of Results excludes
material containing more than a de minimis portion of the data. Review
weights and generated samples for memorized text before distribution.
This review makes no determination about a particular artifact's legal status.

## Software

The core uses Python and PyTorch. The Lab adds Streamlit. See
[package configuration](pyproject.toml) for build requirements and the
[installation guide](REPRODUCING.md) for choosing the PyTorch build.
These are selected installed distributions and their reported metadata,
not a complete inventory of all transitive or bundled software.

| Component | Version inspected | License metadata |
|---|---|---|
| [PyTorch](https://github.com/pytorch/pytorch) | 2.14.1+cpu | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT |
| [Streamlit](https://github.com/streamlit/streamlit) | 1.68.0 | Apache-2.0 |
| [NumPy](https://github.com/numpy/numpy) | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| [pandas](https://github.com/pandas-dev/pandas) | 3.1.2 | BSD-3-Clause |
| [Altair](https://github.com/vega/altair) | 6.4.0 | BSD-3-Clause |
| [PyArrow](https://github.com/apache/arrow) | 26.0.1 | Apache-2.0 |

Python 3.12.10 ran the audit. Setuptools builds the package. Dependencies
are installed separately. If distributing a runtime or image, inventory that
specific build and review its included licenses and third-party notices.
