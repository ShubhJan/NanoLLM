# NanoLLM research report

**Phase 1 · Tokenization measurements, 17 December 2026**

## Corpus and split

[Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
is a subset of William Shakespeare's works distributed by Andrej Karpathy
with [char-rnn](https://github.com/karpathy/char-rnn#data). No separate
copyright notice or license for this specific compilation was verified.
We make no claim about edition rights or permission to redistribute it.
Only metadata and measurements are included in the report.

The source branch can change. The pinned SHA-256 of the measured bytes is
`86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`.
The [run snapshot](results/phase1.json) includes split, tokenizer and ID
checksums. Reproduce using the [Phase 1 commands](README.md#reproduce-phase-1).

The unmodified UTF-8 text contains 1,115,394 bytes and as many Unicode code
points. Split before fitting at floor(9N/10), with half-open character ranges
[0, 1,003,854) for training and [1,003,854, 1,115,394) for validation.
No characters were shuffled. The boundary may cut a passage. Windows and
merges cannot cross it because each split is encoded and sampled separately.

## Tokenization methodology

The character tokenizer used every training code point, sorted by numeric
value. Validation contained zero unseen characters. Unseen ones raise an error.
**BPE fitting was limited to the first 65,536 training bytes.** From 256
single-byte IDs it added 256 rules, breaking frequency ties by the smallest
numeric pair. The first pair (101, 32), letter e followed by space, appeared
1,791 times and became ID 256. Ordered rules were applied to the entirety
of both splits without special tokens or regex pre-tokenization.

## Results

One CPU run on the local Windows host, Python 3.12.10 and torch 2.14.1+cpu.
Durations use a monotonic performance counter around fit and encode calls
only. Bytes per token divides UTF-8 source bytes by the number of token IDs.

| Measure | Character | BPE (64 KiB fit) |
| --- | ---: | ---: |
| Vocabulary | 65 | 512 |
| Training tokens | 1,003,854 | 529,567 |
| Validation tokens | 111,540 | 60,249 |
| Bytes/token, train | 1.0000 | 1.8956 |
| Bytes/token, validation | 1.0000 | 1.8513 |
| Bytes/token, combined | 1.0000 | 1.8911 |
| Fit seconds | 0.0174 | 2.4092 |
| Encode train seconds | 0.1395 | 0.9986 |
| Encode validation seconds | 0.0134 | 0.0946 |
| Tokenizer JSON bytes | 120 | 3,046 |
| Train ID bytes | 2,007,708 | 1,059,134 |
| Validation ID bytes | 223,080 | 120,498 |
| Repeat verification peak working set (MiB) | 224.1 | 265.3 |

The separate Windows verification processes included Python, PyTorch, the
repeated fit, fresh ID lists and reloaded tensors. All IDs matched and both
splits decoded exactly. Elapsed time and process memory vary across runs.
Even BPE used more bytes for stored uint16 IDs than the original text.

## Research questions

1. For the same source text, how does character tokenization versus BPE change
   sequence length and held-out predictive quality?
2. With a fixed tokenizer and training token budget, how do Nano and Small
   differ in validation loss, training time and peak memory?

## Hypotheses

- BPE will encode repeated strings in fewer tokens, fitting more text into a
  fixed token window. A larger vocabulary may offset some savings by increasing
  the size of the embedding and output matrices.
- Small may reduce validation loss relative to Nano at a higher memory cost.
  Under a limited training budget it may also underfit. Record both outcomes
  without assuming either one.

## Future model comparison plan

1. Freeze the source, split and encoding policies above. For a separate
   document-level study, define the split before fitting any tokenizer.
2. For the tokenizer comparison, fix the decoder preset and expose both models
   to the same training documents for the same number of passes. Record token
   counts, vocabulary sizes, parameter counts and actual compute time.
3. Score the same held-out text with the same boundary conventions. Token-level
   losses have different units across tokenizers. For a lossless encoding,
   report bits per UTF-8 byte as total negative log likelihood in nats divided
   by the product of ln(2) and the number of original bytes scored. Exclude
   padding and document treatment of boundary tokens.
4. For the preset comparison, keep tokenizer, token budget, effective tokens
   per update, optimizer schedule, precision and hardware fixed. Compare
   validation cross-entropy within that tokenizer. Use a separate controlled
   experiment if testing a single architectural change.
5. Record the code revision, resolved configuration, random seeds, software
   versions, hardware and measurement procedure. Repeat matched seeds and
   report variation. There is currently no independent test split.

## Experiment configurations

Use [the proposed dimensions](configs/presets.toml). These are candidate
comparisons, with no runs scheduled.

| Purpose | Preset | Tokenizer | Primary observation |
| --- | --- | --- | --- |
| Future correctness check | Debug | Character | Shifted targets and causal visibility |
| Tokenization comparison | Nano | Character and BPE | Tokens per byte and held-out bits per byte |
| Capacity comparison | Nano and Small | Same fixed tokenizer | Validation loss, elapsed time and peak memory |

## Limitations

The presets vary depth, width and context together. Changing tokenizer also
changes the number of output classes and text covered by a context window.
Neither comparison alone can isolate all of these effects. Local compute
training throughput and cloud training cost remain unmeasured. The 64 KiB
prefix may emphasize early speakers. Token-level perplexities across these
tokenizers are not directly comparable because token lengths and prediction
units differ.

## Conclusions

BPE shortened the sequences for this corpus. No language model was trained,
so there is no evidence yet about predictive quality.
