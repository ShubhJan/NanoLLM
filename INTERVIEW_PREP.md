# Interview preparation

## Phase 1 · From text to next-token examples

Tokenization is a reversible way to label pieces of text with integers.
IDs name categories. A larger ID conveys no greater importance. Vocabulary
size V counts the labels available, while sequence length counts the labels
used to write one particular text. A label can stand for more than one
character, so a larger vocabulary can yield a shorter sequence.

### Follow one string through the code

1. In `nanollm/data/corpus.py`, `acquire` checks the raw bytes and
   `split_text` takes a chronological prefix and suffix. Fitting before
   splitting leaks information because validation can influence which
   characters get IDs or which merges win. Even a rare validation symbol
   can change the IDs assigned by sorting.
2. In `nanollm/tokenization/character.py`, `CharacterTokenizer.train` sorts
   distinct code points. Training on `banana` assigns a = 0, b = 1, n = 2.
   Encoding gives [1, 0, 2, 0, 2, 0]. Here V = 3 and length = 6.
3. In `nanollm/tokenization/bpe.py`, `ByteBPE.train` starts with UTF-8
   bytes. For example, é is one code point but bytes [195, 169]. A visible
   grapheme may itself contain several code points. BPE may split a UTF-8
   character, so `decode` joins all bytes before interpreting them. Strict
   decoding catches broken sequences. Replacement mode displays U+FFFD for
   invalid bytes and loses information.
4. In `nanollm/data/prepared.py`, `prepare` fits only the training split,
   encodes both separately and writes two compact files. `load_prepared`
   checks hashes, verifies decoded text and returns one long tensor per split.

### Derive BPE by hand

Start with `abababab`. Its UTF-8 IDs are [97, 98, 97, 98, 97, 98, 97, 98].
The seven adjacent positions give four ab pairs and three ba pairs.
Merge ab into 256, producing [256, 256, 256, 256]. The pair (256, 256)
occurs three times when counting overlaps. Only two disjoint replacements
fit, yielding [257, 257]. A single remaining pair has frequency one, so
stop. The two new IDs mean ab and abab respectively.

`pair_counts` counts overlapping neighbors. When counts tie, the smallest
integer pair wins. `merge` uses one internal string symbol per ID so Python
can replace disjoint pairs efficiently. Encoding replays rules in learned
order. Reversing the order would try to form 257 before 256 exists.

### Why shift targets?

Self-supervised learning uses the text to supply its own labels. For
`banana` with T = 5, X is `banan` and Y is `anana`. The first position
asks what follows b, and the last asks what follows banan. Each row uses
six source tokens to create five prediction tasks.

In `nanollm/data/batches.py`, `batch` views one [N] split as [N−T, T+1]
overlapping windows. It selects B rows and takes all but the final column
for X and all but the initial column for Y. Each result is [B, T], with
rows indexing examples and columns indexing time. A separate random
generator per split keeps validation calls from changing future train draws.

### Interview questions and debugging

| Question or symptom | Answer or first check |
| --- | --- |
| Why is the final start N−T−1? | Its final target is at index N−1. Test N = T+1, which leaves exactly one start. |
| How can I spot shifted labels? | For [8, 0, 5, 2], expect X = [8, 0, 5] and Y = [0, 5, 2]. Check the last target too. |
| Why does Hindi fail when decoding one token at a time? | A token can end midway through a UTF-8 sequence. Join bytes first. |
| Why did line endings change? | Text-mode reads can normalize CRLF. Compare SHA-256 and decode raw bytes explicitly. |
| What if a validation character is missing? | Report it and fail strict character encoding. Byte BPE can represent it via base bytes. |
| How do I catch a merge-order bug? | Train on `bcbcbcabxab`. Encoding `abc` must merge bc before ab. |
| Does lower token perplexity prove a better tokenizer? | Different token units change the metric. Compare bits per byte on identical held-out text. |

## Phase 0.5 environment exercises

See [the smoke tests](tests/test_environment.py) for these small examples.

**Why use a virtual environment?** Each project can have its own set of
packages. Running pip through the Python inside `.venv` puts packages in
that environment. Editable installation tells it where to find NanoLLM
source files even when the current directory is elsewhere.

**What is a tensor?** A tensor stores numbers along zero or more axes.
A scalar has shape `[]`, a three-entry vector has shape `[3]`, and a
two-row, three-column matrix has shape `[2, 3]`. The dtype describes how
each number is stored, for example int64 for integers or float32 for real
values with limited precision.

Addition pairs corresponding entries, so [1, 2, 3] + [4, 5, 6] gives
[5, 7, 9]. Matrix multiplication takes row-column dot products. Multiplying
a [2, 3] matrix by a [3, 1] column produces [2, 1]. The first row of the
test gives 1 × 2 + 2 × 0 + 3 × (−1) = −1.

**What does backward do?** With `requires_grad=True`, PyTorch records the
operations needed to differentiate a result. For y = x² at x = 3, the
forward value is 9. Calling `y.backward()` applies the chain rule and stores
the derivative 2x = 6 in `x.grad`. The value of x stays at 3.

**What changes the parameter?** For loss (w − 1)² at w = 3, the derivative
is 2(w − 1) = 4. One stochastic gradient descent (SGD) step with learning
rate 0.25 subtracts 0.25 × 4 from w, giving 2. The loss drops from 4 to 1.
`zero_grad()` clears prior gradients because successive backward calls
accumulate them. This example uses one scalar and no model.

## Phase 0 paper exercises

## Concepts

An autoregressive model assigns a probability to each next token given its prefix.
A token ID is a category. Two consecutive IDs need not represent similar text.
An embedding table will map these categories to learned vectors.

## Mathematics

By the chain rule, the probability of a sequence is

```text
P(x₁, …, xₙ) = ∏ᵢ P(xᵢ | x₁, …, xᵢ₋₁).
```

For one prediction with correct token y and predicted probabilities p,
cross-entropy with a one-hot target is −ln p(y). If the distribution is uniform
over V tokens, the loss is ln V nats. This gives a reference value for reasoning
about a future loss calculation. It is not an observed training metric.

## Tensor shapes

Imagine a character tokenizer and the text `MATH`. A single example uses
`M A T` as input and `A T H` as targets. At the middle position the model may
use `M A` to predict `T`. Seeing the final input token would reveal the answer.

For Debug, take batch size B = 1, sequence length T = 3, width D = 64 and
heads H = 4. V is the size of the full tokenizer vocabulary.

| Quantity | Shape | Reason |
| --- | --- | --- |
| Input IDs and target IDs | [1, 3] each | One target per input position |
| Embedded sequence | [1, 3, 64] | One vector per position |
| Queries, keys and values | [1, 4, 3, 16] each | Each head receives 64 / 4 features |
| Attention scores | [1, 4, 3, 3] | Each query compares with every key before masking |
| Logits | [1, 3, V] | One score for each possible next ID |

## Implementation decisions

- Each residual addition requires compatible shapes. Returning the feedforward
  output to width 64 lets it update the Debug residual stream.
- Each full-head RoPE rotation uses pairs of coordinates. A head width of 16
  gives eight pairs.
- Character tokens make the shift easy to inspect. BPE can change how much
  text fits in the same token window.

## Debugging

Before writing code, draw the allowed attention entries for the three positions.
The rows should admit one, two and three keys respectively, including the current
position. A useful future test would change the last input token and check that
earlier logits stay unchanged with randomness disabled.

## Interview questions

1. Why can all positions be evaluated together when training on a known sequence?
   Explain how the causal mask restricts each row.
2. Why does a window of T next-token pairs require T + 1 consecutive tokens?
   Write the two overlapping slices for `MATH`.
3. If a tokenizer adds one special token, which dimensions change?
   Trace V through the embedding table and output head.
