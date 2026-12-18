# NanoLLM research report

## Phase 6 · Controlled experiments · 18 December 2026

### Questions and protocol

1. At fixed decoder width, how do the baseline and modern Debug architectures
   differ on the same character targets? Does reducing the modern feedforward
   width to nearly match the baseline count change that observation?
2. At a fixed Debug training token budget, how much raw text does each
   tokenizer expose, and how many bits per byte does each model assign to
   the same held-out bytes?
3. Can Nano BPE train on this CPU within 15 minutes? How does its learned
   distribution behave on fixed prompts? When does a KV cache help?

**Environment.** Windows 11, Intel Core Ultra 5 125H, 18 logical processors,
15.61 GiB visible RAM and 4.70 GiB available at preflight. Python 3.12.10,
torch 2.14.1+cpu, editable NanoLLM, FP32. Git HEAD was `c23d4e6` with
uncommitted code. That commit alone cannot reproduce these results.
[PowerShell reproduction commands](README.md#reproduce-phase-6) cover the
pilot, runs, scoring, samples, benchmarks, charts and tests. Each training
run has its own `results/runs/<id>/` records and local
`checkpoints/<id>/{latest,best}.pt`. The fixed-budget comparisons evaluate
`latest.pt`. Text samples use the lowest sampled validation loss.

**Data.** The existing pinned Tiny Shakespeare chronology, training-only
character vocabulary and 64 KiB BPE fitting prefix are described in
[Phase 1](#corpus-and-split). Training uses random windows with replacement
drawn by a dedicated seed-42 generator. Python, model initialization and
PyTorch also use seed 42. Every sampled validation check replays 16 batches
using seed 43. The starting and ending scores in the training tables refer
to this fixed sample. The sampled windows can overlap.

**Systematic validation.** Each stream starts fresh at the chronological
boundary with no training context. The first ID supplies context and cannot
be predicted without an earlier ID. For context C, the first window predicts
positions 1 through C. Each later window ends half a context farther along,
or at the stream end. It uses as much of the preceding C-token context as
possible. The last window is right-aligned. Input positions restart at
zero within each window. Only previously unscored targets contribute to
the sum. For the aligned suffix, the scorer also masks excluded initial
labels. Batches contain at most 16 windows. The [scorer](nanollm/evaluation/validation.py)
uses evaluation mode without gradient recording, sums token losses in
float64 and restores the original model mode.

For total negative log likelihood L in nats over N predictions, the mean
cross-entropy is L/N and perplexity is exp(L/N). For M bytes from those
exact targets, bits per byte (BPB) is L/(M ln 2). Character IDs contribute
their encoded UTF-8 lengths. Each BPE ID contributes the literal bytes in
its vocabulary entry, including fragments of code points. Token-level
perplexities are meaningful only within one tokenization. This validation
split was used for checkpoint selection. **There is no independent test set.**

### Nano pilot and training decision

Separate processes used four CPU threads and the Nano BPE preset. Each
fresh model ran five warmup AdamW updates and 20 timed updates, then a
sampled validation check. This short measurement probes cost. Validation
samples and target counts change with batch size. Their losses are not
a basis for choosing a batch size here.

| Batch | Mean step ms | Median ms | p95 ms | Targets/s | Peak process MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| [4](results/phase6/pilot-b4.json) | 34.04 | 33.23 | 40.95 | 15,041 | 323.75 |
| [8](results/phase6/pilot-b8.json) | 57.46 | 55.32 | 68.63 | 17,822 | 385.82 |
| [16](results/phase6/pilot-b16.json) | 85.46 | 84.12 | 97.26 | 23,965 | 440.23 |

Batch 16 had the highest measured throughput, with memory well within
available RAM. The planned 4,000 updates projected about 342 active seconds
at the pilot mean. The 900-second limit left room for setup, evaluation,
saving and slower sustained operation. The full run took 453.87 active
seconds and 466.44 trainer seconds. Pilot speed overestimated sustained
speed. No cloud resources were used.

**Full Nano settings.** Modern decoder with four blocks, D = 128, four heads,
SwiGLU width 384, context 128, RoPE, RMSNorm, zero dropout and tied weights.
Its 512-ID BPE model had 924,288 parameters. Batch 16 contributed 2,048
targets per step. AdamW used betas (0.9, 0.95), weight decay 0.01 and
global norm clipping at 1. The learning rate warmed to 0.0003 in 100
updates then decayed by cosine to 0.00003. Evaluation ran every 250 updates
on 32,768 sampled targets. The [CSV](results/runs/phase6-nano-bpe/metrics.csv)
records individual training-batch losses every 25 updates.

| Step | Training batch loss | Sampled validation loss | BPE perplexity |
| ---: | ---: | ---: | ---: |
| 0 | — | 6.2744 | 530.8112 |
| 500 | 3.3371 | 3.5385 | 34.4154 |
| 1,000 | 2.9831 | 3.1487 | 23.3055 |
| 2,000 | 2.5350 | 2.8999 | 18.1730 |
| 3,000 | 2.4701 | 2.8467 | 17.2305 |
| 3,750 | 2.1040 | 2.8202 | 16.8246 |
| 4,000 | 2.2915 | 2.8281 | 16.9128 |

The [run summary](results/runs/phase6-nano-bpe/summary.json) records
8,192,000 targets. The lowest sampled score occurred at update 3,750.
The small increase at the end warrants checking more seeds and validation
samples before attributing it to overfitting.

### Controlled Debug comparisons

All four Debug runs started from fresh random initialization in separate
processes, avoiding the prior run's mid-schedule pause. They used four
threads, D = 64, two blocks, four heads, T = 64, batch 8, 1,000 updates,
zero dropout, biases and tied weights. The rate warmed to 0.001 over 30
updates and decayed to 0.0001. AdamW settings and clipping matched Nano.
Validation used 8,192 sampled targets every 100 steps. All three character
runs had the same sampled validation X/Y digest. The BPE run kept the
token-count budget and the decoder dimensions of modern Debug.

| Run and curve data | Parameters | Sampled loss, initial → final | Within-tokenizer perplexity, initial → final | Targets | Target bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Debug baseline char](results/runs/phase6-baseline/metrics.csv) | 75328 | 4.1882 → 2.3796 | 65.905 → 10.801 | 512000 | 512000 |
| [Debug modern char](results/runs/phase6-modern/metrics.csv) | 87552 | 4.2213 → 2.0745 | 68.120 → 7.961 | 512000 | 512000 |
| [Debug modern char F96](results/runs/phase6-matched/metrics.csv) | 75136 | 4.1949 → 2.0690 | 66.346 → 7.917 | 512000 | 512000 |
| [Debug modern BPE](results/runs/phase6-debug-bpe/metrics.csv) | 116160 | 6.2525 → 3.7169 | 519.299 → 41.136 | 512000 | 970127 |
| [Nano modern BPE](results/runs/phase6-nano-bpe/metrics.csv) | 924288 | 6.2744 → 2.8281 | 530.811 → 16.913 | 8192000 | 15521436 |

The [accounting report](results/phase6/accounting.json) replays each
training sampler, counts Y bytes with repetitions and verifies the final
generator state. It also records validation batch digests, per-run settings
and timing. Training loss in the curves describes the batch before the
update. Validation uses the updated model. Vertical scales vary by panel.

![Logged training batches and validation curves](results/phase6/charts/loss.svg)

**Fixed-width comparison.** Baseline uses learned positions, LayerNorm
and GELU. Modern switches to RoPE, RMSNorm and SwiGLU. At feedforward
width 128, modern adds 12,224 parameters. Width is controlled while parameter
count and compute differ. Reducing the modern feedforward width to 96
removed 12,416 parameters, leaving 75,136, just 192 fewer than baseline.
Both modern configurations had lower sampled loss than baseline in these
runs. Their small separation needs replication. Changing three components
together cannot attribute the result to any one of them.

![Debug architecture outcomes](results/phase6/charts/architecture.svg)

### Training performance

| Run | Mean step ms | Median step ms | Targets/s | Active s | Trainer wall s | Process peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Debug baseline char | 7.30 | 6.35 | 70106 | 7.30 | 10.67 | 281.34 |
| Debug modern char | 17.45 | 14.35 | 29348 | 17.45 | 20.62 | 283.55 |
| Debug modern char F96 | 20.14 | 13.56 | 25422 | 20.14 | 24.07 | 281.94 |
| Debug modern BPE | 36.25 | 21.78 | 14122 | 36.25 | 40.57 | 282.43 |
| Nano modern BPE | 113.47 | 106.61 | 18049 | 453.87 | 466.44 | 443.53 |

Step durations include obtaining batches, transfer, forward and backward
passes, clipping and AdamW. All completed updates count, including warmup.
Active throughput excludes validation, logging and checkpoint writes.
Trainer wall time includes setup through the final evaluation and metric
write, excluding interpreter startup and terminal serialization. Process
peaks are Windows working-set high-water marks observed through the last
measurement. The runs were sequential. System load and clock speed can
change. In particular, the narrower modern run had a lower median step
time but a higher mean than the full-width modern run.

![Parameter counts and measured training throughput](results/phase6/charts/resources.svg)

### Systematic held-out results

For the [full reachable character stream](results/phase6/validation-characters.json),
111,539 of 111,540 characters were scored. Baseline, modern and modern F96
had losses 2.40414, 2.05525 and 2.05038 nats per character, respectively.
The first validation BPE token spans three bytes. BPE therefore scores
60,248 of 60,249 tokens. For direct byte comparisons we excluded three
initial bytes from the targets of every model, keeping them as available
context. The [aligned records](results/phase6/validation.json) verify the
same SHA-256 for all 111,537 scored bytes, positions [3, 111540) within
validation. The scored region is 99.9973% of the original validation bytes.

| Final checkpoint | Scored tokens | Nats/token | Token perplexity | Bits/byte | Scoring s | Targets/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Debug baseline char | 111537 | 2.40418 | 11.0693 | 3.46850 | 2.000 | 55764 |
| Debug modern char | 111537 | 2.05528 | 7.8091 | 2.96515 | 3.260 | 34212 |
| Debug modern char F96 | 111537 | 2.05041 | 7.7711 | 2.95811 | 2.687 | 41502 |
| Debug modern BPE | 60248 | 3.70377 | 40.6003 | 2.88631 | 1.590 | 37886 |
| Nano modern BPE | 60248 | 2.81764 | 16.7372 | 2.19575 | 4.847 | 12430 |

These measurements include window construction, device transfer, forward
passes and loss accumulation. They exclude checkpoint and data loading
and the byte-coverage audit. Aligned bytes still permit different amounts
of preceding text because the context limits are in tokens.

The [step 3,750 Nano checkpoint](results/phase6/validation-nano-best.json)
also scored slightly better systematically than step 4,000, with 2.81143
nats per BPE token, perplexity 16.6336 and 2.19091 BPB on the same bytes.

### Tokenization and text budget

One warmup and three timed encodings per split used the existing tokenizer
artifacts. All encodings matched the stored IDs. Durations are medians in
seconds. The last column averages every complete 64-ID window in the split.

| Encoding | V | Split | Tokens/byte | Bytes/token | Encode s | Bytes in 64 tokens |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Character | 65 | Train | 1.0000 | 1.0000 | 0.04475 | 64.00 |
| Character | 65 | Validation | 1.0000 | 1.0000 | 0.00333 | 64.00 |
| BPE | 512 | Train | 0.5275 | 1.8956 | 0.43662 | 121.32 |
| BPE | 512 | Validation | 0.5402 | 1.8513 | 0.02791 | 118.49 |

Debug's embedding and output matrices have 4,160 entries each with
characters and 32,768 each with BPE. Nano BPE uses 65,536 each. Tying
adds zero separate output weights in all three cases. At 512,000 training
targets, modern Debug BPE reached 2.88631 BPB versus 2.96515 for modern
Debug characters. The BPE model also had 28,608 more parameters and saw
970,127 target bytes versus 512,000. Tokenization changes the vocabulary,
sampled passages and effective raw context. This comparison controls the
token budget, leaving byte exposure and parameter count unequal. Nano's
2.19575 BPB comes from a wider, deeper model with longer context and
16 times as many training targets. That comparison cannot isolate
tokenization.

### CPU generation measurements

One CPU thread, FP32, one sequence, greedy decoding, seed 42, prompt
`KING:` (five IDs for both encodings), final checkpoints and no attention
diagnostics. For each length and mode a warmup preceded 20 timed trials,
alternating which mode ran first. All 240 timed outputs matched their
paired greedy IDs. This checks within-model agreement only. Raw trials are
available for [baseline](results/phase6/inference-baseline.json),
[modern](results/phase6/inference-modern.json) and
[Nano](results/phase6/inference-nano-bpe.json).

Prefill measures the first input tensor and forward pass. Time to first
token (TTFT) also includes selection of the first ID. Both are medians.
Total latency includes prefill, selection and any cache rebuilds. It
excludes loading weights, prompt encoding, final decoding and saving.
p95 is the 19th sorted observation of 20. Throughput divides all generated
tokens by total elapsed generation time over the 20 trials.

| Model | New IDs | Path | Prefill ms | TTFT ms | Total median ms | Total p95 ms | Tokens/s | Rebuilds | KV KiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Debug baseline | 48 | uncached | 0.733 | 0.782 | 77.53 | 219.62 | 462.83 | 0 | 0 |
| Debug baseline | 48 | cached | 0.927 | 1.015 | 53.55 | 270.53 | 545.96 | 0 | 52 |
| Debug baseline | 160 | uncached | 0.791 | 0.839 | 210.37 | 412.35 | 674.84 | 0 | 0 |
| Debug baseline | 160 | cached | 0.789 | 0.866 | 251.55 | 394.04 | 600.66 | 100 | 64 |
| Debug modern | 48 | uncached | 1.124 | 1.173 | 67.54 | 79.12 | 710.73 | 0 | 0 |
| Debug modern | 48 | cached | 1.079 | 1.125 | 54.46 | 76.60 | 748.97 | 0 | 52 |
| Debug modern | 160 | uncached | 0.895 | 0.929 | 198.08 | 220.93 | 800.54 | 0 | 0 |
| Debug modern | 160 | cached | 0.824 | 0.860 | 190.04 | 206.46 | 830.01 | 100 | 64 |
| Nano BPE | 48 | uncached | 1.757 | 1.799 | 142.06 | 204.12 | 322.61 | 0 | 0 |
| Nano BPE | 48 | cached | 1.783 | 1.824 | 86.75 | 116.13 | 512.38 | 0 | 208 |
| Nano BPE | 160 | uncached | 2.513 | 2.566 | 967.17 | 2428.23 | 128.90 | 0 | 0 |
| Nano BPE | 160 | cached | 2.383 | 2.440 | 600.94 | 997.09 | 236.12 | 36 | 512 |

![Greedy throughput with and without a cache](results/phase6/charts/inference.svg)

All three 48-token cases had lower median latency with caching. For 160
tokens, cached baseline took 251.55 ms versus 210.37 ms uncached. Modern
Debug showed a small median reduction and Nano a larger one. After the
window fills, every shift requires a fresh prefill. The shorter Debug
context incurred 100 rebuilds versus Nano's 36. The high tail latencies,
including Nano uncached p95 of 2,428.23 ms, illustrate timing variability.
The short baseline had a worse cached p95 despite lower median latency.
These observations do not establish a speedup on other prompts or devices.

**Memory.** The theoretical KV payload equals 2 × layers × batch × heads
× stored positions × head width × 4 bytes. The stored positions peak at
min(C, 5 + new IDs − 1). The table shows that estimate in KiB. Summing
the actual live key and value tensor sizes matched each estimate. It excludes
temporary copies, scores, activations, weights and allocator overhead. Whole
process peaks measured across both modes were 197.90 MiB for baseline,
196.88 MiB for modern Debug and 207.42 MiB for Nano. These process peaks
cannot isolate incremental cache overhead.

![Context limit and peak cache tensor payload](results/phase6/charts/cache.svg)

### Threats to validity and next experiments

- Only one initialization seed, one dataset and a single chronological
  validation split were used. The sampled validation curves repeatedly
  reuse windows and influence checkpoint selection. A future study should
  repeat seeds and reserve independent test text before training.
- Fixed token budgets change byte exposure and prediction difficulty across
  tokenizers. Match raw text, compute and context in bytes where practical.
  Isolate one architectural choice per run and report uncertainty.
- These small models have different depth, width, vocabulary cost and
  data reuse from large language models. Scaling changes optimization,
  data requirements and memory bottlenecks. One laptop's timing reflects
  host load, scheduling and CPU kernels. It cannot predict GPU throughput
  or establish general architectural rankings for larger systems.
- CUDA support remains unverified. No GPU throughput, cloud cost or
  improvements from more data are inferred here.

### All Nano generations

The [raw generation file](results/phase6/nano-samples.json) contains all
1,152 new token IDs and the separate prompt and continuation strings.
Each request used the same best sampled checkpoint (step 3,750), CPU,
one thread, a fresh cache, 128 new BPE tokens, seed 42 reset per request
and no stop strings. The display includes each original prompt directly
followed by its unedited continuation. A prompt can end inside the first
generated word. For example, the continuation after “To be” can begin
with “tter”. No output was selected for quality.

#### A · Greedy · `KING:`

<pre>KING: you brothere's master,
I'll not save the sight of this spirit
Of graced sights to make the sight off,
I'll tell him to be so much in place.

LEONTES:
What is thy son,
I'll not save the same of God's sake.

DUKE VINCENTIO:
Why, </pre>

#### B · Temperature 0.8 and top-k 20 · `KING:`

<pre>KING: they have a stay, sir, 'tis prevented,
Became to the hotty and men as this, as it in
I will by my heart and his son, where I have done.

Yand:
What is gone? that's thy like you gave my tears.
Give spersing of thy linetables for mine.

LUCIO:
She s</pre>

#### C · Temperature 1 and top-p 0.9 · `KING:`

<pre>KING: they have a stay, for a sking.

KING RICHARD III:
Procircry: so do you love my honourable imprison!
Mut thou hadst been thee by my appear?

Second Servingman:
To churchy solver earth; thou hast bring soldiers?

CAMILLO:
</pre>

#### A · Greedy · `ROMEO:`

<pre>ROMEO: so speak to make a strange and sport:
Thou art not so much to make a sight.

LUCIO:
Why, then, then, thou art thou art thou art against the market.

LEONTES:
Why, then, thou art thou hast thou despite of thy brothers.

KI</pre>

#### B · Temperature 0.8 and top-k 20 · `ROMEO:`

<pre>ROMEO: they have you done:
But 'tis past it by God for silence they satisfied.

AUTOLYCUS:
I am not like it. There is a daughter, the finest
the thisturer, which in theirs the majesty.
O, I will been a kind with tables with mine.

LUCIO:
She s</pre>

#### C · Temperature 1 and top-p 0.9 · `ROMEO:`

<pre>ROMEO: shall speak more gentleman?
Ah, bring me as new like hence,
Is is contrarinate butchery times
Betwill'd to right a motion. This incustom!

QUEEN ELIZABETH:
O you charge spake, and he is worth the children's life pluck name;</pre>

#### A · Greedy · `To be`

<pre>To better, I'll please you, my lord.

KING RICHARD II:
Why, then, thou art thou hast thou despair.

LEONTES:
Why, then, thou art thou hast thou despair;
For thou hast thou not so much of thy brother,
I'll not save the same of </pre>

#### B · Temperature 0.8 and top-k 20 · `To be`

<pre>To better of stage of the king.

KING RICHARD II:
Ah, how hath bid the since of her brain,
Your pretty court children, then mistress, appear
To read of what he comes.
But whow they are perceived this child!

ROMEO:
Let us prayers and </pre>

#### C · Temperature 1 and top-p 0.9 · `To be`

<pre>To bet my father so acry
A gentleman of the children of her craken!
Is this be courtier'd by honourable imagine;
Mut this osance finds the breath of function,
Being wash these hath ingry sput and banish the could
As with a fold, in part, naves, </pre>

**Observations.** Several outputs contain speaker labels, line breaks
and short recognizable phrases. Greedy decoding repeats “thou art” and
“Why, then”. Sampling produces invented strings such as “Procircry”,
grammatical errors such as “I will been” and abrupt subject changes.
Fixed-length generation cuts some words short. The samples provide no
evidence for reliable dialogue, character consistency or originality
relative to the training corpus.

## Phase 5 · Autoregressive generation · 18 December 2026

**Question.** Can incremental decoding preserve the reference context and
greedy outputs, and what does the cache cost on this CPU?

**Model.** The existing `checkpoints/phase4-local-debug/best.pt` at step
1,000 contains the modern Debug decoder, 87,552 unique parameters and a
64-position context. The [loader](nanollm/inference/loader.py) reconstructed
the exact FP32 model and verified the 65-character tokenizer. Both hashes,
resolved dimensions and runtime metadata accompany the outputs. No new
training or corpus access was needed for generation.

### Actual samples

Each prompt received 200 new tokens under each of three policies using
cache prefill and seed 42 reset per request. A used greedy argmax. B used
temperature 0.8 and the 20 highest logits. C used temperature 1.0 and
the smallest probability prefix reaching 0.9. The [complete records](results/phase5/generations.json)
store the prompt and continuation separately, with all IDs and settings.
Three complete outputs appear below, with each prompt prepended verbatim.

**A · `KING:`**

```text
KING:
The the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the
```

**B · `ROMEO:`**

```text
ROMEO:
As loul shad may the my chard'd to fat,
Core fake of ford heed lake that react be
t and the no hen,
To thou, and eavie the my cheant hindet flercill the yould no not preat not hey
As both. I pair, be
```

**C · `To be`**

```text
To be is loulf a days,
The my chard'd, onot nour mane thou fear heed lake that he crake to our prand heer
To thou, in ceavie the my, me to hing thall colve wour hareng not preaten, folf buth then,
Ofir, bu
```

The greedy speaker prompts produced identical continuations. All three
greedy runs settled into repetitions of “the”. Sampling produced more
varied word lengths, punctuation and line breaks. Examples include the
invented forms “eavie” and “hindet” and the grammatically broken phrase
“the my”. The continuations lose sentence structure, repeat phrases across
prompts and end mid-thought. The same seed across requests can contribute
to shared wording. The results show local spelling and layout patterns
without coherent dialogue. They cannot establish a best sampling policy.

### Phase 5 CPU measurements

[Reproduce](README.md#reproduce-phase-5) with the fixed
[Phase 5 script](scripts/phase5.py). The [raw trials](results/phase5/measurements.json)
use Windows, Intel Core Ultra 5 125H, one PyTorch CPU thread, Python 3.12.10,
torch 2.14.1+cpu, batch size one, greedy decoding and the same checkpoint.
Each prompt, length and mode had one warmup and five measured trials.
The order of the two modes alternated. Each entry is a median across its
five measurements. Paired columns show **uncached / cached**.

| Prompt | Prompt IDs | New IDs | Prefill ms | Total ms | Tokens/s | Cached peak KiB | Rebuilds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `KING:` | 5 | 48 | 2.972 / 3.963 | 179.39 / 163.66 | 267.57 / 293.30 | 52 | 0 |
| `KING:` | 5 | 200 | 3.438 / 3.433 | 998.72 / 880.88 | 200.26 / 227.04 | 64 | 140 |
| `ROMEO:` | 6 | 48 | 3.752 / 3.250 | 235.16 / 174.56 | 204.11 / 274.98 | 53 | 0 |
| `ROMEO:` | 6 | 200 | 3.625 / 3.054 | 1016.80 / 1078.49 | 196.70 / 185.44 | 64 | 141 |
| `To be` | 5 | 48 | 3.059 / 3.188 | 179.50 / 145.72 | 267.41 / 329.39 | 52 | 0 |
| `To be` | 5 | 200 | 2.788 / 3.437 | 864.88 / 861.17 | 231.25 / 232.24 | 64 | 140 |

- Prefill measures the initial input tensor construction and model call.
  Total time covers the generation loop, including prefill, model calls,
  sampling and cache rebuilds. It excludes model loading, prompt encoding,
  final text decoding and file I/O. Each trial uses generated IDs divided
  by total loop seconds for throughput.
- All greedy IDs matched in every warmup and measured trial. A separate
  FP32 check fed prefixes of lengths 1 through 65 for each prompt and
  its greedy continuation. The largest absolute difference between cached
  and reference last-position logits was 3.33786 × 10⁻⁶. The check used
  absolute and relative tolerances of 1e-5. Near-tied logits can still
  change decisions in other models or on different hardware.
- Each layer caches K and V with shape [1,4,S,16]. Two layers at four
  bytes per scalar require 2 × 2 × 4 × S × 16 × 4 = 1,024 S bytes.
  Peak values above measure tensor payload only. Uncached runs retain
  zero KV bytes and perform zero cache rebuilds. Transient concatenation
  storage, model activations and process memory are outside this count.
- The last sampled ID is never fed back. With P prompt IDs already clipped
  to context C and N positive draws, the final prediction conditions on
  the last C or fewer of P+N−1 available IDs. The cache rebuilds
  max(0, P+N−1−C) times. At 200 draws, most
  calls must recompute all 64 retained inputs, including both layers.

**Interpretation.** Median times were lower with caching for every 48-token
case. At 200 tokens, cached `KING:` was faster, cached `ROMEO:` was slower,
and the two `To be` medians differed by less than 4 ms. Recomputing shifted
windows and copying K/V both cost time. Five trials on one small model do
not establish a universal speedup, a GPU result or the cause of each timing
difference.

## Phase 4 · First training run · 18 December 2026

**Question.** Does a randomly initialized modern Debug decoder improve
next-character predictions on a fixed sample of held-out Tiny Shakespeare
after 1,000 CPU updates?

**Protocol.** The [resolved configuration](results/runs/phase4-local-debug/config.json)
records 87,552 unique parameters, 65 characters, width 64, four heads,
two RoPE/RMSNorm/SwiGLU blocks, hidden width 128, tied embeddings, biases
and no dropout. The checked Phase 1 files supply 1,003,854 training and
111,540 validation tokens. Each update samples eight independent windows
of 64 targets with replacement from training only. Positions can repeat.
The total 512,000 targets do not imply coverage of 512,000 distinct positions.

We used one FP32 AdamW group with betas (0.9, 0.95), weight decay 0.01
and global gradient norm clipping at 1. The rate rose linearly to 0.001
at update 30 and fell by cosine decay to 0.0001 at update 1,000. Python,
PyTorch and the training generator used seed 42. A separate seed 43 fixed
16 validation batches of eight windows, 8,192 target observations per
evaluation. Positions can overlap within and between windows. This sample
is reused for checkpoint selection. There is no independent test set.

**Execution.** Python 3.12.10, torch 2.14.1+cpu and four CPU threads on
Windows. The [environment](results/runs/phase4-local-debug/environment.json)
records two invocations on the uncommitted working tree at `c23d4e6`.
That commit alone does not contain the training source. The [reproduction
commands](README.md#reproduce-phase-4) use a fresh ID. The measured ID was
`phase4-local-debug`.

### Sampled validation and individual training batches

Each training value is the mean cross-entropy of the single batch used for
that update, measured before changing the weights. Validation uses the
updated model in evaluation mode. Loss units are nats per character.
Perplexity is exp(mean validation loss). The [full CSV](results/runs/phase4-local-debug/metrics.csv)
also records the rate, pre-clip norm and cumulative throughput every 25 steps.

| Completed steps | Training batch loss | Validation loss | Validation perplexity |
| ---: | ---: | ---: | ---: |
| 0 | — | 4.221264 | 68.1195 |
| 50 | 3.016546 | 3.076322 | 21.6785 |
| 100 | 2.687994 | 2.682561 | 14.6225 |
| 200 | 2.431995 | 2.401862 | 11.0437 |
| 300 | 2.351446 | 2.299183 | 9.9660 |
| 400 | 2.219707 | 2.241274 | 9.4053 |
| 500 | 2.232023 | 2.177210 | 8.8217 |
| 600 | 2.189960 | 2.145195 | 8.5437 |
| 700 | 2.161431 | 2.118373 | 8.3176 |
| 800 | 2.137331 | 2.097740 | 8.1477 |
| 900 | 2.013884 | 2.081163 | 8.0138 |
| 1,000 | 2.160160 | 2.074498 | 7.9605 |

### Timing, recovery and independent checks

- The first 50 updates took 1.944 active seconds at 13,169 targets/s.
  The trainer measured 8.189 seconds including setup and validation and
  observed a peak process working set of 282.19 MiB. This pilot kept the
  full schedule. Pausing added the validation measurement at step 50.
- The second process restored `latest.pt` at step 50 and completed updates
  51–1,000. Its trainer wall time was 45.225 seconds. Combined trainer time
  was 53.414 seconds, well within the approximate ten-minute budget. Each
  segment is timed from trainer entry through its last evaluation and CSV
  write. Imports, time between invocations and the terminal checkpoint
  and summary writes are excluded. Peak process working set observed
  across the two processes was 282.35 MiB, including Python and PyTorch.
- The [summary](results/runs/phase4-local-debug/summary.json) records 38.861
  seconds spent obtaining training batches, moving them, computing gradients
  and updating weights. Dividing 512,000 by unrounded active time gives
  13,175.33 targets/s. Validation, logging and serialization are excluded.
- The best validation score was at step 1,000. Both local files under
  `checkpoints/phase4-local-debug/` were 1,109,993 bytes and had identical
  SHA-256 digests. Restricted loads of each confirmed all 26 trainable tensors
  were finite and differed from their seeded initial values. All 26 AdamW
  counters reached 1,000. Recomputing the loss from float64 log-sum-exp
  minus the target logit on independently sliced validation windows gave
  2.0744980266 for each file, within 1e-6 of the logged result. All 41 CSV
  rows matched the checkpoint history. A completed resume made no updates.

**Interpretation.** Held-out loss decreased at every recorded evaluation,
including the final interval where the single training-batch loss rose.
The data support learning on this validation sample. One seed and one
sample cannot establish accuracy on other texts, architectural superiority,
optimal hyperparameters or cloud performance. BPE token perplexity has a
different prediction unit. Use matched text and bits per byte for a future
tokenizer comparison.

## Phase 3 · Decoder variants · 18 December 2026

**Question.** Can the position encoding, normalization and feedforward
network be changed independently while preserving the next-token contract
and causality of the baseline?

**Method.** Both variants used identical [preset dimensions](configs/presets.toml),
the saved tokenizers and training split from Phase 1, tied embeddings,
linear biases, zero dropout, epsilon 1e-5 and seed 42. The modern variant
used a rotary base of 10,000. The CPU inspection runs used one compute
thread, float32, PyTorch 2.14.1+cpu and Python 3.12.10. The [commands](README.md#reproduce-phase-3)
recreate the [recorded measurements](results/phase3.json).

### Phase 3 parameter counts

These are unique trainable parameters counted on 12 instantiated models.
The two vocabulary sizes came from the saved tokenizers. Each total was
independently checked against the formulas below.

| Size | Character baseline | Character modern | BPE baseline | BPE modern | Increase for either tokenizer |
| --- | ---: | ---: | ---: | ---: | ---: |
| Debug | 75,328 | 87,552 | 103,936 | 116,160 | 12,224 |
| Nano | 686,464 | 867,072 | 743,680 | 924,288 | 180,608 |
| Small | 4,033,280 | 5,148,672 | 4,147,712 | 5,263,104 | 1,115,392 |

Let V be vocabulary size (65 or 512), D model width, C maximum context,
L depth and F hidden width. With biases enabled, each linear projection
from m to n contributes mn + n parameters. Both variants have four D → D
attention projections per block. The number of heads changes their layout
without changing their combined size.

| Source | Baseline | Modern |
| --- | ---: | ---: |
| Token table and tied head | VD | VD |
| Position parameters | CD | 0 |
| Attention per block | 4D² + 4D | 4D² + 4D |
| Two normalizers per block | 4D | 2D |
| Feedforward per block | 2DF + F + D | 3DF + 2F + D |
| Final normalizer | 2D | D |

Summing those rows gives the following totals for the reported settings.

```text
Baseline = (V+C)D + L(4D² + 2DF + 9D + F)  + 2D
Modern   = VD     + L(4D² + 3DF + 7D + 2F) + D
Change   = LF(D+1) − CD − (2L+1)D
```

RoPE removes CD learned positions. RMSNorm removes one D-vector of offsets
at each of 2L+1 sites. SwiGLU adds a D → F projection per block. In Debug
this means 16,640 extra projection parameters minus 4,096 positional and
320 offset parameters. Untying would add VD to either model. With biases
disabled, omit linear offsets and LayerNorm offsets from the table.

### Actual initialization and gradient checks

| Observation | Baseline Debug, character | Modern Debug, character | Modern Nano, BPE |
| --- | ---: | ---: | ---: |
| X and Y shape each | [4,64] | [4,64] | [2,16] |
| Attention weights per block | [4,4,64,64] | [4,4,64,64] | [2,4,16,16] |
| Logits shape | [4,64,65] | [4,64,65] | [2,16,512] |
| Initial loss in nats/token | 4.18340063 | 4.21437883 | 6.14234829 |
| Float64 reference loss | 4.18340069 | 4.21437923 | 6.14234875 |
| Gradient L2 norm | 2.99729061 | 3.87904167 | Forward only |
| Finite gradient tensors | 28/28 | 26/26 | Forward only |
| Tensors changed by SGD | 28/28 | 26/26 | No step |
| Maximum earlier-logit change | 0 | 0 | 0 |
| Maximum later-logit change | 1.264545 | 1.772122 | 2.541964 |

The two Debug runs used a dedicated batch generator with the same seed.
SHA-256 of compact JSON containing both input and target IDs matched
exactly (`a42f39eee25223269c3567c30b6fa9254f0adc22fc1bd8af0bdbfe88ea504683`).
Independent log-sum-exp minus the selected logit, averaged over all supplied
labels, agreed with each cross-entropy within 1e-6. For each run, the
second half of each input was changed in evaluation mode before any update.
Earlier logits were bitwise identical and all future-key probabilities
were zero. Each Debug model then received one SGD update with learning
rate 0.01. Updated parameters were finite. No weights were saved.

### Evidence and limits

All 76 tests passed. Two seeded Phase 2 fixtures retained identical state
and logit fingerprints after the change. All eight component combinations
ran on small fixtures. The same seed makes initialization reproducible
within each model. Different module shapes and construction orders can
consume different random draws across variants.

The initial losses cannot rank the architectures. At fixed F the gated
network adds a matrix multiplication, so these are neither equal-parameter
nor equal-compute comparisons. A future ablation should change one component
at a time and hold the tokenizer, training text and split, sampled windows,
seeds, training budget, optimizer schedule, context and model size fixed
where practical. Report actual counts and compute. A separate study could
adjust F to better match parameter budgets. No such training was run.

## Phase 2 · Baseline decoder verification · 18 December 2026

**Question.** Does a randomly initialized decoder consume the Phase 1
examples with the correct causal dependencies and next-token objective?

**Method.** The [inspection script](scripts/inspect_model.py) loaded the
existing Tiny Shakespeare artifacts and sampled from the training split.
Model construction and the independent batch generator each used seed 42.
The runs used Python 3.12.10, PyTorch 2.14.1+cpu, one compute thread and
float32 on Windows. Learned positions, pre-LayerNorm, GELU, biases and
weight tying were enabled with zero dropout. See the [architecture and
reproduction commands](README.md#reproduce-phase-2).

### Observed shapes and loss

| Quantity | Debug, character | Nano, byte BPE |
| --- | --- | --- |
| Integer inputs and shifted targets | [4,64] each | [2,16] each |
| Embedded sequence | [4,64,64] | [2,16,128] |
| Learned position vectors | [64,64] | [16,128] |
| Packed QKV projection | [4,64,192] | [2,16,384] |
| Attention probabilities per layer | [4,4,64,64] | [2,4,16,16] |
| GELU activations | [4,64,128] | [2,16,384] |
| Vocabulary logits | [4,64,65] | [2,16,512] |
| Initial mean cross-entropy, nats/token | 4.18340063 | 6.28325748 |

Debug processed 256 labels. Backpropagation produced 28 finite gradient
tensors with combined L2 norm 2.99729061. One SGD step at learning rate
0.01 changed all 28 unique parameter tensors and left every value finite.
Nano processed 32 labels in evaluation mode with no update. No weights
were retained.

### Independent checks

- For both actual batches, a separate evaluation perturbed every token in
  the second half of each row. Earlier logits were bitwise equal (maximum
  absolute difference 0). Later logits changed in both models. Future-key
  probabilities were exactly zero and the largest row-sum error was
  2.39 × 10⁻⁷ or less.
- Summing log(sum(exp(logits))) minus the correct class logit for every
  supplied label, then taking the mean, agreed with both losses within 10⁻⁶.
  The model passes raw logits to PyTorch cross-entropy for numerical stability.
- The offline suite also compared attention against a two-position hand
  calculation and PyTorch's causal attention in float64. All 52 tests passed,
  including 32 from the previous phases. The state dictionary round trip
  reproduced evaluation logits exactly.

### Parameter accounting

Use V for vocabulary size, C for maximum context, D for embedding width,
F for hidden width, L for depth and b = 1 for enabled biases or 0 otherwise.
Each LayerNorm has D trainable scales and bD offsets. Projections split
the width across heads, so H adds no separate parameter multiplier.

| Component | Unique parameters |
| --- | ---: |
| Token and position embeddings | (V + C)D |
| QKV and output projection per block | 4D² + 4bD |
| MLP per block | 2DF + b(F + D) |
| Two LayerNorms per block | 2D(1 + b) |
| Final LayerNorm | D(1 + b) |
| Bias-free LM head | 0 extra when tied, VD when untied |

With the default b = 1 and tied weights the total is
`(V + C)D + L(4D² + 2DF + 9D + F) + 2D`. The shared mask and dropout
have no trainable parameters. All six instantiated counts matched this formula.

| Preset | Character V = 65 | BPE V = 512 |
| --- | ---: | ---: |
| Debug | 75,328 | 103,936 |
| Nano | 686,464 | 743,680 |
| Small | 4,033,280 | 4,147,712 |

**Limits.** The two losses are initialization checks on different token
units, windows and model sizes. They cannot rank architectures or tokenizers.
The single update establishes gradient flow. There is no training curve,
held-out model evaluation, generation result or throughput benchmark.
Small was instantiated for counting only. Accelerator execution was untested.

## Phase 1 · Tokenization measurements · 17 December 2026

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

The [preset dimensions](configs/presets.toml) support the completed baseline
check and two proposed comparisons. No training runs are scheduled.

| Purpose | Preset | Tokenizer | Primary observation |
| --- | --- | --- | --- |
| Completed Phase 2 check | Debug | Character | Shifted targets and causal visibility |
| Tokenization comparison | Nano | Character and BPE | Tokens per byte and held-out bits per byte |
| Capacity comparison | Nano and Small | Same fixed tokenizer | Validation loss, elapsed time and peak memory |

## Limitations

The presets vary depth, width and context together. Changing tokenizer also
changes the number of output classes and text covered by a context window.
Neither comparison alone can isolate all of these effects. Phase 6 measures
local Debug and Nano throughput. Cloud training cost remains unknown. The 64 KiB
prefix may emphasize early speakers. Token-level perplexities across these
tokenizers are not directly comparable because token lengths and prediction
units differ.

## Conclusions

BPE shortened the sequences for this corpus. The decoder checks establish
mechanical correctness on the tested inputs. Phase 4 measured improvement
on fixed held-out character windows. Phase 6 extends this to systematic
validation and controlled single-seed comparisons. Replication and
equal-text-budget comparisons remain open.
