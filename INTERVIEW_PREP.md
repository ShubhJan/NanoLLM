# Interview preparation

## Learning roadmap for the finished MVP

Use one topic per session. Predict a result on paper, run the named test,
change one thing on a scratch branch, then explain the observation in your
own words. Keep experiments away from the recorded checkpoint directories.
Use `python -m unittest discover -s tests -p test_batches.py -v` with the
appropriate test filename. The phase notes below contain longer derivations.

### 1. Data and tokenization

- **Start with** Unicode, bytes, lists and half-open slices. Trace
  [stories and build](nanollm/data/documents.py), [prepare and load_prepared](nanollm/data/prepared.py),
  [ByteBPE.train and encode](nanollm/tokenization/bpe.py) and [batch](nanollm/data/batches.py).
- **Work it out.** `abab` has two adjacent `ab` pairs and one `ba` pair.
  The first merge produces `[256,256]`. With five IDs and context three,
  `N−T=2` starts are legal. Start one uses IDs at positions 1–3 to predict 2–4.
- **Debug** the last start by deliberately subtracting one from the bound.
  Run `test_batches.py`. **Build** a toy split with a validation-only emoji
  and prove that training merges stay fixed.
- **Interview.** Why can equal vocabulary sizes be incompatible?
  ID meanings follow the ordered rules learned from each training corpus.

### 2. Embeddings and attention

- **Start with** matrix multiplication, indexing and softmax. Read
  [Transformer._forward](nanollm/model/transformer.py) and
  [CausalSelfAttention.project_heads and forward](nanollm/model/attention.py).
- **Work it out.** For batch 1, length 3, width 8 and two heads,
  `Q,K,V` each have shape `[1,2,3,4]`. A dot product of 6 becomes 3
  after division by `√4`. Equal allowed scores at query 1 give `[½,½,0]`.
- **Debug** a reversed triangle by changing just the final ID and comparing
  earlier logits in `test_attention.py`. **Build** a manual one-head
  reference with two tokens and compare each intermediate tensor.
- **Interview.** Why mask before softmax? A masked score of negative
  infinity contributes zero to both numerator and denominator.

### 3. Transformer architecture

- **Start with** linear layers, residual connections and gradient paths.
  Follow [DecoderBlock.forward](nanollm/model/block.py),
  [Transformer.num_parameters](nanollm/model/transformer.py) and
  [ModelConfig.from_preset](nanollm/model/config.py).
- **Work it out.** A residual adds two `[B,T,D]` tensors. A tied
  `512 × 128` embedding contributes 65,536 parameters once, although
  input lookup and output projection both use it.
- **Debug** double counting by comparing `state_dict()` with
  `parameters()` in `test_transformer.py`. **Build** a layer-by-layer
  shape and parameter ledger for Debug before running `scripts/inspect_model.py`.
- **Interview.** What makes this decoder autoregressive? Each position
  sees the prefix through itself and receives the following ID as its target.

### 4. RoPE, RMSNorm and SwiGLU

- **Start with** sine, cosine, RMS and elementwise products. Trace
  [RotaryEmbedding.forward](nanollm/model/rope.py), [RMSNorm.forward](nanollm/model/normalization.py)
  and [SwiGLU.forward](nanollm/model/feedforward.py).
- **Work it out.** A quarter turn maps `(1,0)` to `(0,1)`. For
  `[3,4]` the RMS is `√12.5` before epsilon. A zero SiLU gate gives
  zero gated activation even if the up projection is nonzero.
- **Debug** a missing position offset with `test_rope.py`. **Build**
  a two-coordinate rotation check that preserves the squared norm and
  a gated-MLP parameter comparison at two hidden widths.
- **Interview.** Why adjust MLP width? SwiGLU adds a third projection,
  changing the parameter budget at equal width.

### 5. Loss, AdamW and training

- **Start with** derivatives, negative log likelihood and moving averages.
  Read [train_step, learning_rate and make_optimizer](nanollm/training/steps.py)
  alongside [Transformer._forward](nanollm/model/transformer.py).
- **Work it out.** A correct-token probability of 0.25 costs `ln 4` nats.
  With peak LR 0.0003 and 100 warmup steps, step 25 uses 0.000075.
  AdamW applies weight decay separately from the adaptive gradient update.
- **Debug** an extra target shift by writing out one four-token example.
  **Build** a scheduler table at the first, warmup-end and final update.
  Compare with `test_training.py`.
- **Interview.** Why clear gradients? PyTorch accumulates them across
  backward calls unless the training loop resets them.

### 6. Checkpoints and reproducibility

- **Start with** state dictionaries, hashes and random generators.
  Follow [train and _recover_run](nanollm/training/loop.py),
  [capture_rng, restore and load_checkpoint](nanollm/training/checkpoint.py)
  and [export_bundle](nanollm/inference/bundle.py).
- **Work it out.** A snapshot after step 3 of 6 resumes at step 4.
  With `B=2,T=4` it already accounts for 24 targets. The schedule still
  ends at step 6.
- **Debug** a mismatched tokenizer in `test_inference_loader.py`.
  **Build** a temporary interrupted-versus-continuous experiment using
  the fixtures in `test_checkpoints.py`. Compare parameters and batch IDs.
- **Interview.** Why is a seed insufficient? The generator has advanced
  and AdamW has accumulated moments. An inference bundle omits both.

### 7. Sampling and generation

- **Start with** probability distributions and cumulative sums. Trace
  [probabilities and sample_next](nanollm/inference/sampling.py)
  and [generate](nanollm/inference/generation.py).
- **Work it out.** With probabilities `[0.6,0.3,0.1]`, top-k 2 gives
  `[2/3,1/3,0]`. Applying top-p 0.65 next leaves only the first token.
- **Debug** exclusion of the crossing token in `test_sampling.py`.
  **Build** a table comparing greedy and seeded draws at two temperatures
  on fixed toy logits.
- **Interview.** Why is the highest probability insufficient evidence
  of truth? It is a conditional frequency preference for a token.

### 8. KV-cache

- **Start with** attention axes and position offsets. Read
  [LayerCache.append and KVCache.nbytes](nanollm/inference/cache.py),
  [forward_cached](nanollm/model/transformer.py) and the window logic in
  [generate](nanollm/inference/generation.py).
- **Work it out.** For one Nano sequence, two tensors per layer,
  four layers, 128 positions, 128 features and four bytes per FP32
  element give `2 × 4 × 128 × 128 × 4 = 524,288` bytes.
- **Debug** an incorrect offset by comparing logits at the first
  cache rebuild in `test_cache.py`. **Build** a payload calculator and
  compare it with observed bytes after each appended token.
- **Interview.** Why rebuild? Retained hidden states can still encode
  evicted context. Recomputing the suffix preserves rolling-window semantics.

### 9. Evaluation and benchmarking

- **Start with** weighted means, logarithm bases and timing variance.
  Trace [target_windows, score_metrics and evaluate_stream](nanollm/evaluation/validation.py)
  and [timings and benchmark_inference](nanollm/evaluation/benchmark.py).
- **Work it out.** Four tokens costing `8 ln 2` nats over eight bytes
  give perplexity 4 and one bit per byte. Two trials of 10 tokens taking
  one and three seconds give aggregate throughput `20/4 = 5` tokens/s.
- **Debug** overlapping targets in `test_validation.py`. **Build**
  a coverage counter that visits each scored target once, then recompute
  cache speedups directly from the saved trial durations.
- **Interview.** Why compare BPB on aligned bytes? Token lengths differ,
  and even byte normalization cannot equalize different test content.

### 10. Playground architecture

- **Start with** function boundaries, session state and safe HTML.
  Follow [select_model, generate and diagnostics](playground/app.py),
  [discover, attention and distributions](playground/lab.py),
  [domain_summary](playground/reports.py) and [heatmap](playground/views.py).
- **Work it out.** UI layer 2 and head 3 select indices 1 and 2.
  Eight input tokens produce an `8 × 8` matrix with 28 masked future cells.
- **Debug** a stale result by changing model and prompt. Use
  `test_playground.py` to trace a missing file. **Build** a read-only
  widget showing the selected tokenizer's byte count with a pure helper
  and an offline test.
- **Interview.** What should be shared? Cache verified evaluation models
  across reruns. Keep prompts, sampling states and generated output local
  to their requests and browser sessions.

## Phase 8 · Domain specialization

**Build Mode backlog.** Save these questions for a later review.

- **Where is a model's domain stored?** Eldritch and Storyteller have
  separate learned weights and BPE merges. They start from the same seed
  and architecture in fresh processes, with no transferred checkpoint or
  optimizer history. Equal seeds can reproduce the same initial weights.
  A unified conditioned decoder would share weights and use an explicit
  input signal to request a particular style.
- **Why hold out complete works?** A random window split can expose nearby
  passages or even the same targets in training and validation. Assigning
  whole works first and fitting on training bytes only avoids that leakage.
  Related themes and phrases can still appear on both sides.
- **What does a separator guarantee?** Three LF characters preserve a visible
  break without changing the 512-way output. A sampled `[B,T]` window can
  still span adjacent documents inside a split. The causal mask does not
  reset at those line breaks. Separate token streams keep validation isolated.
- **How do we check the mapping?** Tensor shapes alone cannot distinguish
  two 512-entry dictionaries. Check model, tokenizer and dataset digests
  before interpreting token IDs. Then verify the saved stream decodes to
  the corresponding split. See [documents.py](nanollm/data/documents.py)
  and [prepared.py](nanollm/data/prepared.py).
- **How can we spot memorization?** Search generated spans in the training
  corpus, vary prompts and compare train and held-out behavior. An exact
  match can be a common phrase. A novel string can still be incoherent.
  A sample alone cannot establish broad generalization or memorization.
- **Can we rank these models by perplexity?** Each prediction unit and
  held-out distribution depends on the domain. Bits per byte removes one
  token-length effect, but the underlying texts still differ. Compare
  systems on the same held-out bytes and with matched budgets.

### Future work only

Review editions, collaborators, translations and jurisdiction for Arthur
Conan Doyle, Jane Austen, Mary Shelley, H. G. Wells and Charles Dickens.
Build independent work-level splits and deduplicate across editions.
For a later shared model, fit one training-only tokenizer, reserve and
test explicit author/style IDs, balance exposure and compare conditioned
and unconditioned generation against single-domain models on identical
held-out texts. Audit copying, bias, style control and prompt sensitivity.
No such extension is part of the current implementation.

## Phase 7 · NanoLLM Lab

Run the [local playground](REPRODUCING.md#launch-nanollm-lab) and trace a
`KING:` request from [widgets](playground/app.py) through
[model adapters](playground/lab.py) into [generation](nanollm/inference/generation.py).

- **Why cache the model?** Streamlit reruns the script on interactions.
  Loading weights repeatedly costs time. The shared model stays in evaluation
  mode. Each request gets its own random generator and KV cache. The last
  output belongs to the browser session.
- **Why verify two hashes?** Two tokenizers can have the same vocabulary
  size yet assign different meanings to ID 318. A reviewed checkpoint
  digest identifies the weights. The tokenizer digest protects the ID mapping.
  The existing restricted loader also checks configuration and state.
- **Why can one BPE token look like `\xF0`?** A UTF-8 character can span
  several byte tokens. Show incomplete fragments as hex and decode a full
  sequence together. The generation engine uses replacement decoding for
  invalid generated byte sequences.
- **Which attention cell can I trust?** Row `q` describes how that head
  weights keys `0..q`. The upper triangle is masked. Check the input IDs,
  layer, head, row sums before rounding and the absence of gradients.
  A large weight alone cannot explain a prediction.
- **Why does filtering increase the displayed top probability?** Removing
  candidates redistributes probability over survivors. With masses 0.6,
  0.3 and 0.1, keeping two makes the first probability 0.6 / 0.9. The
  table ranks the sampler's result without renormalizing its ten visible rows.
- **Why might the research score differ from the model card?** Check the
  snapshot hash, evaluation method and units in [reports.py](playground/reports.py).
  Nano's best and final checkpoints are 250 updates apart.
- **How do you test a UI without large files?** Exercise the same adapters
  against tiny fixtures, including missing files and hostile markup. Then
  verify real model switching, exact token IDs and layout in the running app.
  The [display helpers](playground/views.py) escape text before inserting
  it into HTML while the download preserves the original decoded text.

## Phase 6 · Evaluation and experiment backlog

These tasks can wait until the MVP is complete. Use the
[reproduction commands](REPRODUCING.md#reproduce-phase-6) and the saved results.

### Account for every target

- [ ] Label a ten-token sequence 0 through 9. With context 4 and stride 2,
  [target_windows](nanollm/evaluation/validation.py) first scores targets
  1–4. The next input is positions 2–5. It predicts positions 3–6, of
  which only 5–6 are new. The final two groups score 7–8 and 9. Verify
  the mask in [test_validation.py](tests/test_validation.py). The first
  ID lacks a preceding validation token and there is no beginning marker.
- [ ] Follow the [B,T,V] logits into per-target negative log probabilities.
  B counts windows, T positions and V classes. Masked targets use −100.
  Sum only scored losses and divide by the number of scored labels.
  Averaging window means equally would overweight a short final group.
- [ ] Compare a stride of 1 with half the context. A smaller stride repeats
  more computation to give each new target a longer prefix. The model can
  assign a different probability even though each target is scored once.
  Compare byte hashes, window counts, losses and elapsed seconds.

### Derive the units

For total negative log likelihood L in nats, N scored tokens and M UTF-8
bytes represented by those targets, loss = L/N, perplexity = exp(L/N)
and bits per byte = L/(M ln 2). For three tokens given probability 1/4
each, L = 3 ln 4. Their perplexity is 4. If they represent six bytes the
score is one bit per byte. Two tokenizations can encode the same text
using different N. The shared denominator M makes byte-level scores
interpretable on identical raw text.

- [ ] Count the bytes of é, 猫 and 😀 as 2 + 3 + 4. Replacing each
  partial BPE byte fragment with a UTF-8 replacement symbol before
  counting would inflate M. Inspect `byte_table` and `coverage`.
- [ ] Compare `scored_sha256` between validation records. For the project
  corpus the first BPE ID spans three bytes. To align suffixes, keep those
  three bytes as context in both encodings and begin scoring at byte 3.
  Check that both yield 111,537 scored bytes.

### Audit the experimental controls

- [ ] Compare the configurations returned by [debug_plan](nanollm/evaluation/experiments.py).
  At D = 64, each extra SwiGLU intermediate feature costs 3D+2 parameters
  per biased block. Reducing F from 128 to 96 across two layers removes
  32 × 2 × 194 = 12,416 parameters. Verify the remaining count difference
  and explain why closer parameter counts still allow unequal compute.
- [ ] Trace `training_exposure`. Replaying the CPU generator should land on
  the saved RNG state. Add the byte lengths of sampled Y entries, including
  repetitions. Two draws can cover the same passage. Exposure is therefore
  different from unique corpus coverage.
- [ ] Read [timings](nanollm/evaluation/benchmark.py). For durations 1, 3,
  2 and 2 seconds with 100 targets per trial, aggregate throughput is 400/8
  = 50 targets per second. Find the 19th sorted observation in 20 trials
  for nearest-rank p95. Compare that observation with the median.
- [ ] Distinguish initial prompt processing, first-token selection and total
  generation. Check that the actual KV payload agrees with
  2 × layers × batch × heads × positions × head width × bytes per scalar.
  Explain why peak process memory also includes the interpreter, model,
  temporary attention tensors and allocator storage.

### Debugging exercises

| Symptom | First check |
| --- | --- |
| Validation count changes with stride | Print the half-open target intervals and inspect ignored labels at overlaps and the tail. |
| Bits per byte looks implausibly low | Recompute total nats and verify raw byte lengths for the exact scored targets. |
| One training variant sees different validation batches | Compare the saved hashes, tokenizers, split checksums, seed, B, T and batch count. |
| A fast GPU measurement seems impossible | Confirm synchronization around timed work. CPU calls can return before queued device work finishes. |
| A larger model has lower validation loss | Check token units, parameter count, text exposure, seeds and context before drawing conclusions. Validation used in selection remains distinct from an independent test. |

## Phase 5 · Generation exercises for after the MVP

Use the [CLI examples](REPRODUCING.md#reproduce-phase-5) and
[unedited samples](RESEARCH_REPORT.md#actual-samples). These exercises
can be done independently when you return to the learning backlog.

### Trace a single prediction

- [ ] Open [loader.py](nanollm/inference/loader.py). Find the restricted
  load, tokenizer checksum and strict parameter load. Two vocabularies can
  have the same size and assign different symbols to ID 3. A hash check
  protects the meaning of each prediction. The model configuration also
  fixes constants such as the rotary base that do not appear in the weights.
- [ ] Follow [generation.py](nanollm/inference/generation.py) on `KING:`.
  Five prompt IDs give scores of shape [1,5,65]. Position 4 sees the colon
  and predicts the next character. Only `logits[0,-1]` supplies that draw.
  Append the new ID and use it in the next prediction. This is autoregression.
  Evaluation mode disables dropout and inference mode avoids building a
  backward graph.
- [ ] Read IDs 195 and 169 as UTF-8. Together they encode é. The first
  alone is an incomplete prefix. Try the BPE stop test in
  [test_generation.py](tests/test_generation.py) and explain why replacing
  it immediately could trigger a false stop.

### Work out the sampling distribution

Start with logits ln(4), ln(3), ln(2), ln(1). At temperature 1 their
probabilities are 0.4, 0.3, 0.2 and 0.1. At temperature 0.5 the weights
become 16, 9, 4 and 1 before normalization. Lower positive temperatures
sharpen the distribution. At zero, take argmax directly.

- [ ] For temperature 1 and top-p 0.6, retain the first two candidates.
  The first has only 0.4 probability. The second brings the cumulative
  probability to 0.7. After normalization the probabilities are 4/7 and
  3/7. Dropping the crossing token would leave less than 0.6 original mass.
- [ ] Now choose top-k 2 followed by top-p 0.55. The first candidate
  already has 4/7 after top-k normalization, so it wins alone. Compare
  with [sampling.py](nanollm/inference/sampling.py). The probability saved
  by `--diagnostics` belongs to the final policy. A 1.0 greedy probability
  says nothing about the raw model's confidence.

### Derive the cache mask

Let S be the number of stored positions, T the number of new inputs, B
the batch size, H the head count and Dh the head width. Each of L layers
keeps its own pair of [B,H,S,Dh] tensors. The new queries need all visible
keys and values. Earlier queries have already been answered.

```text
Q = rotate(Qnew, positions S through S+T−1)
K = concat(Kpast, rotate(Knew, same positions), dim=2)
V = concat(Vpast, Vnew, dim=2)
scores = Q Kᵀ / √Dh                       [B,H,T,S+T]
scores[i,j] = −∞ when j > S+i
output = softmax(scores, last axis) V     [B,H,T,Dh]
```

For learned positions, add the embedding at S+i before the first block
and omit both rotations. For RoPE, old keys have already been rotated.
Values carry the content to mix and remain unrotated.

- [ ] Draw the allowed mask for S = 2 and T = 2. Its rows are 1110 and
  1111. With zero Q and K, each visible value has equal weight. Take values
  (3,0), (0,6), (6,3), (7,11). Their partial means are (3,3) and (4,5).
  Check the independent fixture in [test_cache.py](tests/test_cache.py).
- [ ] Trace a context of four IDs A B C D followed by E. The next call
  must use B C D E at positions 0–3. Keeping old states for B C D would
  preserve information from A in deeper layers. RoPE's relative score
  property cannot remove that information. Rebuild from the four IDs.
- [ ] Compute the live FP32 storage for Debug with S = 64. Use
  2 × L × B × H × S × Dh × 4 bytes = 65,536 bytes. Check why 48 new
  tokens from a five-token prompt have a peak of 52 KiB. The final draw
  needs no further model call.

### Debugging exercises

| Observation | First check |
| --- | --- |
| First cached token differs | Compare identical prompt suffixes in evaluation mode and inspect the last row of logits. |
| Only the second call differs | Check S, learned position indices, rotation of new keys and the rectangular mask. |
| Divergence begins at token 65 | Recompute the full retained window from position zero and compare next-token scores. |
| Seeded runs depend on earlier requests | Use a fresh device-local generator and a new cache per request. |
| Greedy text repeats “the” | Inspect the last logits before filtering and try top-p. Exact cache agreement can coexist with poor language quality. |
| Caching slows a long run | Count rebuilds, measure prefill separately and compare equal-length runs after warmup. |

## Phase 4 · Training backlog for after the MVP

The exercises below are independent tasks for later. Start with the
[recorded run](results/runs/phase4-local-debug/metrics.csv) and the
[reproduction commands](REPRODUCING.md#reproduce-phase-4).

### Follow one update

- [ ] Trace `train` in [loop.py](nanollm/training/loop.py) into
  [train_step](nanollm/training/steps.py). For B = 8 rows and T = 64
  positions each, X and Y both have shape [8,64]. With V = 65 characters,
  there are [8,64,65] raw scores. Flatten the first two axes to match 512
  labels. Draw the last target for one row to see why shifting twice
  would teach the wrong prediction task.
- [ ] Derive the loss for one target y with scores z. Softmax assigns
  probability exp(zᵧ)/Σⱼ exp(zⱼ). Taking minus its natural log gives
  logsumexp(z) − zᵧ. Cross-entropy performs this computation directly
  from the scores. Mean loss L over N targets gives perplexity exp(L),
  the reciprocal of the geometric mean probability assigned to correct
  labels. A uniform predictor over 65 characters gives perplexity 65.
  Random initial scores can do worse. A longer BPE token changes the unit.
- [ ] Backpropagation stores the loss derivative for each parameter.
  PyTorch adds successive derivatives, so clear old gradients before the
  next batch. Treat all gradients as one long vector g. If its length
  exceeds 1, scale every component by the same factor, approximately
  1/‖g‖. For (3,4), the norm is 5 and the clipped pair is (0.6,0.8).
  A recorded pre-clip norm above 1 is expected. Clipping cannot repair NaNs.

### Work through AdamW and the rate schedule

AdamW keeps two statistics per parameter. The first smooths the gradient
direction. The second smooths squared gradients, so frequent large
gradients increase the denominator. With clipped gradient g, update
number s, rate η, decay λ and moments initialized at zero, the operations
are elementwise.

```text
m = β₁ m + (1 − β₁) g           v = β₂ v + (1 − β₂) g²
m̂ = m / (1 − β₁ˢ)               v̂ = v / (1 − β₂ˢ)
w ← (1 − ηλ) w − η m̂ / (√v̂ + ε)
```

Dividing removes the early bias towards zero. AdamW shrinks the weight
separately from the gradient statistics. The single parameter group also
decays biases and normalization scales. Tying means the token table and
the output projection share one update.

- [ ] For the first scalar gradient 0.5 and betas (0.9, 0.95), check
  m = 0.05 and v = 0.0125. Correcting the bias gives 0.5 and 0.25.
  Estimate the new value for w = 2, η = 0.001 and λ = 0.01. Ignoring
  ε in this example gives 1.99898.
- [ ] Reconstruct the three important local rates. Warmup increases the
  rate gradually as moment estimates begin to form. At s = 1 use
  0.001/30, at s = 30 use 0.001. Then set u = (s − 30)/(1000 − 30)
  and use 0.0001 + 0.0009 × (1 + cos(πu))/2. The cosine reaches
  0.0001 at s = 1,000. Confirm the optimizer receives the rate for the
  current update. A checkpoint at 50 must next use s = 51.

### Separate evidence of fitting from validation

- [ ] Inspect the rows at 900 and 1,000. Training loss rose from 2.0139
  to 2.1602 on two different batches. Validation loss fell from 2.0812 to
  2.0745 on identical windows. The latter comparison controls the sampled
  text. Repeated use for choosing the best checkpoint still leaves a need
  for an independent test set.
- [ ] Compute a validation mean if one batch has 1 target with loss 1
  and another has 3 targets with mean loss 3. Use (1 + 3×3)/4 = 2.5.
  Exponentiate that result once. Averaging perplexities gives a different
  quantity. Trace the check in [test_training.py](tests/test_training.py).
- [ ] Explain both switches in `evaluate`. Evaluation mode disables dropout.
  Disabling gradients saves graph storage. Restore the previous mode even
  if validation raises an exception. Verify that changing evaluation
  frequency leaves future training draws unchanged.

### Practice a restart and debug common symptoms

- [ ] Run the two-command CPU example under a fresh ID. Inspect
  `environment.json` for separate segment boundaries. Confirm the first
  row after 50 is 75 because logs occur every 25 updates. Check 75 ×
  8 × 64 = 38,400 cumulative targets.
- [ ] Read [checkpoint.py](nanollm/training/checkpoint.py). Weights alone
  omit the moments, learning-rate position, random draws and data identity.
  Reconstruct the model first, restore the random states last and compare
  the next update in [the dropout test](tests/test_checkpoints.py).
  Try `--max-steps` on a resume and explain why the trainer rejects a
  changed cosine horizon.
- [ ] Follow the [cloud guide](notebooks/cloud_training.md) through the
  runtime check when a suitable GPU is available. Identify the tokenizer
  hash and both checkpoint files needed for a return to Windows.

| Symptom | First checks |
| --- | --- |
| Loss stays flat on one tiny batch | Inspect labels, nonzero rate, finite gradients, optimizer parameter identity and weight changes. |
| Loss becomes nonfinite | Locate the first failed update. Inspect inputs, logits, rate and pre-clip norm before retrying. |
| Validation fluctuates with unchanged weights | Check evaluation mode, the held-out split and replay of the fixed validation RNG state. |
| Run diverges immediately after restart | Compare the next train window, dropout RNG, AdamW moments, next rate, device, software and thread count. |
| Duplicate metric rows after a crash | Compare the CSV against the latest checkpoint's completed step and saved history. |
| Throughput changes when validation is more frequent | Separate time in optimizer updates from total elapsed time and file I/O. |

## Phase 3 · Modern decoder learning backlog

These exercises can wait until after the MVP. Start with the
[inspection commands](REPRODUCING.md#reproduce-phase-3). Look at the resolved
configuration for the same Debug character batch in both variants.

### 1. Read the shared decoder

- [ ] In [config.py](nanollm/model/config.py), trace how the tokenizer
  supplies V, the preset supplies dimensions and the variant supplies
  three independent choices. Try `variant="modern", feedforward="gelu"`.
  Which parameter groups disappear?
- [ ] In [transformer.py](nanollm/model/transformer.py), find why
  `position_embedding` is absent from the modern state dictionary.
  Then follow [block.py](nanollm/model/block.py). The two residual updates
  are `r = x + Attention(RMSNorm(x))` and `y = r + SwiGLU(RMSNorm(r))`.
  Each represents a [B,T,D] sequence. The final RMSNorm precedes the
  tied vocabulary projection. Loss alignment stays the same.
- [ ] Compare [the tests](tests/test_model_variants.py) with the
  [parameter formulas](RESEARCH_REPORT.md#phase-3-parameter-counts).
  Explain why a model can have more scalar parameters but fewer parameter
  tensors. Each removed bias is a whole tensor, while each extra SwiGLU
  matrix contains many scalars.

### 2. Derive RMSNorm

For one token x with D features, its squared length is Σᵢ xᵢ². Divide by
D to obtain the mean square m, then take a square root to recover the
units of x. Adding ε inside the square root keeps the divisor positive.

```text
m = (1/D) Σᵢ xᵢ²
r = √(m + ε)
yᵢ = γᵢ xᵢ / r
```

With γ initially one, the mean square of y is m/(m+ε), close to one
when m is much larger than ε. Unlike LayerNorm there is no subtraction
of a feature mean. A nonzero constant vector therefore survives.
The learned scale γ has D entries and there is no trainable offset.

- [ ] Work through x = (3,4), ε = 3.5, γ = (2,−1). Here m = 12.5 and
  r = 4, giving y = (1.5,−1). The large ε makes the arithmetic simple.
  The actual decoder default is 1e-5.
- [ ] Find [RMSNorm.forward](nanollm/model/normalization.py). For a Debug
  tensor [4,64,64], the reduction produces [4,64,1]. Why preserve the
  singleton axis? It lets each token's divisor broadcast over its features.
- [ ] Try 1024² in float16. Squaring can overflow before averaging.
  The implementation promotes float16 and bfloat16 inputs before squaring
  and returns the original dtype. Check the zero-input derivative in
  [test_modern_layers.py](tests/test_modern_layers.py).

### 3. Derive rotary positions

After head reshaping, both queries and keys have shape [B,H,T,Dh].
Pair adjacent coordinates (0,1), (2,3), … within the same head. Each
pair i uses angular frequency ωᵢ = θ^(−2i/Dh). Position p rotates it by
α = pωᵢ radians. Multiplying the complex number a + ib by cos α + i sin α
and collecting its real and imaginary parts gives

```text
R(α)(a,b) = (a cos α − b sin α, a sin α + b cos α)
```

The squared components add to (a²+b²)(cos² α+sin² α) = a²+b². Position
zero is the identity. Each rotation matrix has transpose R(−α), so the
dot product for a query at p and a key at s becomes

```text
(R(pω)q)ᵀ R(sω)k = qᵀ R(−pω)R(sω)k = qᵀ R((s−p)ω)k
```

The dot product depends on relative displacement for fixed q and k.
Adding the same offset to both positions cancels. This property does
not determine which keys are visible. Causality still needs the mask.

- [ ] Use Dh = 4 and θ = 4. The two frequencies are 1 and 1/2. For
  position 1, input (1,0,0,2) becomes (cos 1, sin 1, −2 sin 0.5,
  2 cos 0.5) ≈ (0.5403,0.8415,−0.9589,1.7552). Its squared length is 5.
- [ ] Trace [RotaryEmbedding](nanollm/model/rope.py) and
  [project_heads](nanollm/model/attention.py). For Debug, one sine table
  has shape [64,8]. A slice of T positions broadcasts over four heads and
  all batch rows. V is left unchanged because it carries the content to
  be mixed after the scores are computed.
- [ ] In [test_rope.py](tests/test_rope.py), compare positions (2,5)
  and (4,7). Both have displacement 3. Explain why a sequence offset
  alone cannot supply past context.

### 4. Derive SwiGLU

Let G, U and P denote affine projections with the configured bias policy.
The gate first computes a = G(x), then applies SiLU, defined as aσ(a)
where σ is the logistic sigmoid. The value branch computes U(x).

```text
x [B,T,D] ── G → SiLU ──┐
          └─ U ─────────┴─ elementwise product [B,T,F]
                         → P → dropout [B,T,D]
```

Both branches use the same token independently. The product lets one
learned projection control how another contributes. SiLU can be negative
or greater than one, so this gate need not behave like a probability.

- [ ] With gate logits (1,−1,0) and values (4,−1,−4), the gated vector
  is (4/(1+exp(−1)), 1/(1+exp(1)), 0). Check the final projection by
  hand in [test_explicit_gate_up_and_down](tests/test_modern_layers.py).
- [ ] Follow [SwiGLU](nanollm/model/feedforward.py). For Debug, both
  branches and their product are [4,64,128]. The output returns to
  [4,64,64] before the residual addition. Count the additional 64×128
  weights and 128 biases per block compared with GELU.

### Debugging exercises and interview answers

| Question or symptom | What to check |
| --- | --- |
| A constant vector becomes zero in RMSNorm | Look for mean subtraction. Check γ initialization and reduce only over the final axis. |
| Why does RoPE require even Dh? | Every feature must have a partner within the same head. A pair cannot straddle two heads. |
| Rotated lengths change | Check the signs of both sine terms and interleave even and odd outputs before flattening. |
| Offset test fails despite preserved lengths | Check θ, the factor 2i/Dh and which axis selects the table rows. Compare the rotated slice directly. |
| A closed gate still has nonzero output | Inspect the down-projection bias. Zero hidden activations can still produce that offset. |
| Why keep the resolved config with weights? | θ and ε affect outputs without changing trainable shapes. A successful state load alone cannot verify them. |
| Can these initialization losses tell us which model is better? | No. A controlled comparison needs matched data, tokenizer, seeds, training budget and held-out evaluation. |

## Phase 2 · Learning backlog for after the MVP

The owner deferred the conceptual review. These exercises follow the
[baseline inspection run](REPRODUCING.md#reproduce-phase-2) through the source.

### 1. Trace one Debug batch

- [ ] Start in [inspect_model.py](scripts/inspect_model.py). Find the
  two seeds. One controls initial weights, the other the sampled windows.
  Changing model size should leave the sampled windows unchanged.
- [ ] Follow [ModelConfig.from_preset](nanollm/model/config.py) from the
  Debug dimensions to V = 65 from the saved character tokenizer. Verify
  that four heads of width 16 divide D = 64 exactly.
- [ ] In [Transformer.forward](nanollm/model/transformer.py), look up 256
  token vectors for X of shape [4,64]. The 64 learned position vectors
  are shared across four rows. Adding [64,64] to [4,64,64] aligns
  time and width. Repeated tokens at different positions can now differ.
- [ ] In [project_heads](nanollm/model/attention.py), trace [4,64,192]
  → [4,64,3,4,16] → three [4,64,4,16] views → three [4,4,64,16]
  tensors. The two axes of size four are batch and head. Inspect
  `test_projection_and_output_shapes` for unequal sizes that expose swaps.

### 2. Work out causal attention on paper

For query i and key j within a single head, define

```text
sᵢⱼ = (qᵢ · kⱼ) / √Dh        if j ≤ i, otherwise −∞
aᵢⱼ = exp(sᵢⱼ) / Σₖ exp(sᵢₖ)
zᵢ  = Σⱼ aᵢⱼ vⱼ              with dropout disabled
```

If the products being added are independent with roughly unit variance,
the dot product variance grows like Dh. Dividing by √Dh keeps the score
scale roughly stable and reduces early softmax saturation.

- [ ] Set Q = K = V = the 2×2 identity with one head. The first query
  can see only key 0. The second has scores [0, 1/√2]. Its probability
  of key 0 is 1/(1 + exp(1/√2)) ≈ 0.3302. The other probability is
  ≈ 0.6698. With identity values and output projection, the output
  vectors are [1,0] and [0.3302,0.6698]. Compare with
  [test_two_position_hand_calculation](tests/test_attention.py).
- [ ] Draw the T = 3 allowed rows as 100, 110, 111. Masking the diagonal
  would give the first query no valid keys. Masking with zero scores
  would still give future keys positive mass because exp(0) = 1.

### 3. Follow the two residual paths

In [DecoderBlock.forward](nanollm/model/block.py), let the input be x.

```text
r = x + Attention(LayerNorm₁(x))
y = r + MLP(LayerNorm₂(r))
```

Each LayerNorm centers and rescales features within one token, then applies
learned per-feature scale and optional shift. The direct addition leaves a
gradient path through the identity. The second update uses the newly mixed r.
Zeroing both output projections and their biases makes the block an identity.

- [ ] Check this with `test_pre_norm_residual_order` in
  [test_transformer.py](tests/test_transformer.py).
- [ ] Follow [FeedForward](nanollm/model/feedforward.py). At each position,
  64 features become 128, GELU applies g(u) = uΦ(u) with Φ the standard
  normal CDF, then 128 features return to 64. The same matrices act on
  each token. Only attention exchanges information across time.

### 4. Derive the objective and count parameters

- [ ] Take source IDs [6,1,3,4,2]. The batch supplies X = [6,1,3,4] and
  Y = [1,3,4,2]. Every row of logits has one matching label, including
  the final label 2. For a two-class example with logits [0, ln 3] and
  target 1, the loss is ln(1 + 3) − ln 3 = ln(4/3) ≈ 0.2877 nats.
  Passing probabilities to cross-entropy would normalize them again.
- [ ] Check the [count formula](RESEARCH_REPORT.md#parameter-accounting).
  Debug has 65×64 + 64×64 = 8,256 embedding parameters. Each block
  contributes 16,640 attention, 16,576 MLP and 256 normalization
  parameters. Two blocks plus a final 128 yield
  8,256 + 2×33,472 + 128 = 75,328. Untying the classifier adds 4,160.
- [ ] Read `_initialize`. There are 2L residual branches. Under a simple
  independence assumption, scaling each branch by 1/√(2L) offsets the
  increase in variance from summing updates. For Debug the residual
  output weight standard deviation is 0.01. This is a heuristic.

### Debugging exercises

With a fresh model and x from the inspection script, rerun the real-batch
causality check. Try it on Debug and Nano before any update.

```python
model.eval()
cut = x.size(1) // 2
changed = x.clone()
changed[:, cut:] = (changed[:, cut:] + 1) % model.config.vocab_size
with torch.no_grad():
    out = model(x, return_attentions=True)
    other = model(changed)
    assert torch.equal(out.logits[:, :cut], other.logits[:, :cut])
    assert not torch.equal(out.logits[:, cut:], other.logits[:, cut:])
    for weights in out.attentions:
        assert weights.triu(1).count_nonzero().item() == 0
        assert torch.allclose(weights.sum(-1), torch.ones_like(weights[..., 0]))
```

| Symptom | First check |
| --- | --- |
| Earlier logits change with the suffix | Disable dropout with `eval()`, then inspect the triangle above the diagonal. |
| Correct shape but wrong attention | Compare with the independent reference. Check head order, √Dh and softmax over keys. |
| Wrong loss with valid logits | Keep the class axis last. Flatten B and T together and use Phase 1 labels unchanged. |
| Parameter total exceeds expectation by VD | Test Python object identity of the two weights. Equal values alone can be independent parameters. |
| Reload changes logits | Construct the same configuration, load the state dictionary and put both models in evaluation mode. |

### Interview questions and short answers

1. **Why can all targets be scored together?** All prefixes are present
   during scoring. The triangular mask prevents each position from
   using later inputs, even across stacked blocks.
2. **What distinguishes Q, K and V?** Queries express what each position
   seeks, keys determine matching scores and values carry the information
   mixed by attention. A packed projection still has three learned matrices.
3. **Why register the mask as a buffer?** It should move with the model
   without receiving gradients. It is reproducible from C, so snapshots
   of model parameters can omit it.
4. **Why request probabilities before dropout?** Those are the normalized
   rows. Training dropout can change their sums. Detached copies keep
   visualization data independent of the backward graph.
5. **What does tying change?** One matrix receives gradients from both
   lookup and classification. This saves VD parameters and constrains
   the two representations to share values.
6. **What does one optimizer step establish?** It checks a path from
   labels to loss to finite gradients to changed weights. Generalization
   requires a separate evaluation on held-out data.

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
An embedding table maps these categories to learned vectors.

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
position. Phase 2 now checks prefix invariance in the full decoder.

## Interview questions

1. Why can all positions be evaluated together when training on a known sequence?
   Explain how the causal mask restricts each row.
2. Why does a window of T next-token pairs require T + 1 consecutive tokens?
   Write the two overlapping slices for `MATH`.
3. If a tokenizer adds one special token, which dimensions change?
   Trace V through the embedding table and output head.
