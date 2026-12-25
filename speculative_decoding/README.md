# Speculative Decoding — from scratch, end to end

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of speculative_decoding](media/terminal-demo.gif)

Terminal recording of this implementation (Hugging Face / gpt2 -> gpt2-xl (CPU, Intel Xeon 6973P-C)), captured on a GitHub-hosted runner because the models do not fit the development laptop. Pauses longer than three seconds are shortened; the run took 129 seconds. The command, source revision, timed capture and terminal output are saved in `media/`.


A readable implementation of the core algorithm from
**["Fast Inference from Transformers via Speculative Decoding"](https://arxiv.org/abs/2211.17192)**
(Leviathan, Kalman & Matias, ICML 2023; concurrently
[Chen et al. 2023](https://arxiv.org/abs/2302.01318)).

No training, no GPU required, no library `generate()` shortcuts — the entire
draft → verify → accept/reject loop is written out in
[`speculative_decoding.py`](speculative_decoding.py).

## The idea

Autoregressive decoding is slow because each token needs one full forward pass
of a large model, which can be memory-bandwidth-bound at small batch sizes.
Speculative decoding fills that idle compute:

1. **Draft.** A small, cheap model proposes `K` tokens, one at a time, recording
   its probabilities `q(x)`.
2. **Verify.** The large *target* model scores all `K` proposals in **one**
   forward pass, giving the true probabilities `p(x)` at every position.
3. **Accept / reject.** Walk the proposals left to right. Accept token `x` with
   probability `min(1, p(x)/q(x))`. On the first rejection, resample that token
   from the residual distribution `(p − q)₊` (renormalised) and stop the round.
   If all `K` are accepted, take a free **bonus** token from the target's next
   distribution.

Each round costs **one** target forward pass but emits between 1 and `K+1`
tokens. Wall-clock speedup also depends on draft cost and verification overhead.

### Why it's lossless

The accept/reject + residual-resampling rule is constructed so the emitted
tokens are distributed **exactly** as if sampled from the target model alone
(paper, Theorem 1). Speculative decoding changes *speed*, not *output quality*.
`verify_lossless.py` checks this empirically.

## Files

| File | What it does |
|------|--------------|
| `speculative_decoding.py` | The full algorithm: draft loop, parallel target scoring, acceptance test, residual resampling, bonus token. Two implementations: a readable **uncached** reference and a **KV-cached** version (the realistic serving path) that crops the cache on rejection. Plus matching autoregressive baselines. |
| `benchmark.py` | Runs baseline vs. speculative on the same prompt; reports latency, tok/s, speedup, and acceptance rate. KV-cached by default (`--no-cache` for the O(n²) reference). |
| `experiment.py` | K-sweep: measures acceptance rate, the cost ratio c, and wall-clock speedup, and compares the measured speedup with the **paper's closed-form speedup formula**. Saves every timing as JSON. |
| `verify_lossless.py` | Correctness on real checkpoints: greedy output is identical to the target; first-token sampling matches the target distribution (total-variation distance), uncached and KV-cached. |
| `distill_data.py` | Samples text from the target (or, with `--sample-from`, from the draft) and records the target's next-token distribution at every position (top 64 probabilities plus a rest bucket). |
| `distill_draft.py` | Fine-tunes the draft on those distributions with a total-variation or KL loss, tracking estimated acceptance on held-out sequences. |
| `compare_drafts.py` | Runs speculative decoding with several drafts on the same held-out prompts and reports acceptance and speedup with bootstrap intervals and paired differences. |
| `tests/` | Offline tests on toy models: greedy equivalence, cache cropping, and the multi-token joint distribution against the exact target distribution. |
| `results/` | Raw output of the runs reported below. |

## Setup

```bash
cd speculative_decoding
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install pytest                 # only for the offline tests
```

## Run

All three scripts default to the same small pair, **distilgpt2 (draft) +
gpt2 (target)**: about 0.9 GB of downloads on first run, and it fits a laptop
CPU. Any two causal-LM checkpoints that share a tokenizer work via
`--draft` / `--target`.

```bash
python benchmark.py --max-new-tokens 64 --K 4 --temperature 0   # one A/B run
python experiment.py --output results/experiment_cpu.json       # K-sweep vs the formula
python verify_lossless.py                                       # empirical correctness checks

# The pair behind the results below (about 7 GB of RAM in float32)
python benchmark.py --draft gpt2 --target gpt2-xl --K 4 --temperature 0.7
python benchmark.py --no-cache                                  # the O(n^2) uncached reference
```

`benchmark.py`, `experiment.py` and `verify_lossless.py` accept `--device`;
the first two also take `--dtype` and `--top-k`.

Demo command (the pair behind the results below, about 7 GB of RAM): greedy
decoding, so it prints the two identical texts, `outputs identical: True` (the
measured `torch.equal` result), the acceptance rate, the target forward passes
saved, and the speedup as the median of three alternating runs. The recording
at the top is this command on a hosted CPU runner; its first line names the CPU. That
take ran on an Intel Xeon runner and printed 1.10x. An earlier take of the same
command, on a runner whose CPU was not recorded, printed 0.70x with the same
tokens; its output is in `results/hosted_cpu/demo_takes/`.

```bash
python benchmark.py --draft gpt2 --target gpt2-xl --max-new-tokens 96 --K 4 --temperature 0 --repeats 3
```

## Results: measured vs the paper's formula

`experiment.py` on GitHub-hosted runners, **CPU only**: 4 vCPUs (2 torch
threads), 16 GB RAM, Linux, torch 2.5.1+cpu, float32, KV-cached. 96 new
tokens at temperature 0.7, one prompt, a warm-up run and then timed repeats per
setting (median time, mean acceptance). Three draft/target pairs were each run
three times on whatever runner GitHub assigned, nine runs in all.

**On these CPUs speculative decoding lands between a modest speedup and a
slowdown, and which one depends on the machine.**

| run | draft -> target | runner CPU | cost ratio c | repeats | best speedup in the sweep | greedy, K=4 |
|---|---|---|---|---|---|---|
| 3 | `gpt2 -> gpt2-xl` | Intel Xeon 6975P-C | 0.094 | 10 | 1.19x at K=3 | 1.11x |
| 3 | `distilgpt2 -> gpt2-large` | AMD EPYC 7763 | 0.162 | 10 | 0.85x at K=1 | 1.13x |
| 3 | `distilgpt2 -> gpt2-xl` | AMD EPYC 7763 | 0.093 | 10 | 0.81x at K=4 | 0.71x |
| 2 | `gpt2 -> gpt2-xl` | AMD EPYC 9V74 | 0.130 | 10 | 0.81x at K=6 | 0.73x |
| 2 | `distilgpt2 -> gpt2-large` | Intel Xeon 6973P-C | 0.110 | 10 | 1.07x at K=4 | 1.59x |
| 2 | `distilgpt2 -> gpt2-xl` | Intel Xeon 6975P-C | 0.054 | 10 | 1.15x at K=4 | 1.00x |
| 1 | `gpt2 -> gpt2-xl` | Intel Xeon 6975P-C | 0.091 | 3 | 1.40x at K=6 | 1.12x |
| 1 | `distilgpt2 -> gpt2-large` | AMD EPYC 7763 | 0.158 | 3 | 0.85x at K=2 | 1.09x |
| 1 | `distilgpt2 -> gpt2-xl` | AMD EPYC 7763 | 0.095 | 3 | 0.76x at K=4 | 0.68x |

- The 4 runs that landed on Intel Xeon runners all have a draft length that is
  faster than plain decoding (best 1.07x to 1.40x). The 5 runs on AMD EPYC
  runners are slower at every draft length in the sweep (best 0.76x to 0.85x).
- Within one run the timings are tight (the ten baseline repeats in the first
  row span 20.4s to 20.6s), so the spread is between machines.
- The greedy column is a separate single-prompt run at K=4 and ranges from
  0.68x to 1.59x; it depends on how much of that one continuation the draft
  gets right.
- In all nine runs greedy decoding returned exactly the target model's own
  output (`outputs identical: True` in every `benchmark_*.txt`), and in the
  sweeps target forward passes fell from 96 to between 24.7 and 60.0.

### Why the formula overshoots on a CPU

The paper's formula charges a verification step, one target forward over K+1
new positions, the same as a single-token forward. That holds when the hardware
has idle parallel capacity. Run 3 times that step directly: on these runners it
costs 1.60x to 3.45x a single-token forward.

`gpt2 -> gpt2-xl` on Intel Xeon 6975P-C (c = 0.094, baseline 4.68 tok/s):

| K | acceptance | target forwards | verification cost | measured speedup | formula, `c*(K+1)+1` | with measured verification cost |
|---|---|---|---|---|---|---|
| 1 | 70.6% | 56.5 | 1.60x | 0.88x | 1.44x | 0.95x |
| 2 | 69.5% | 44.5 | 1.74x | 1.05x | 1.70x | 1.08x |
| 3 | 72.0% | 37.5 | 1.76x | 1.19x | 1.90x | 1.22x |
| 4 | 70.0% | 35.5 | 1.90x | 1.15x | 1.89x | 1.17x |
| 6 | 73.8% | 29.4 | 2.08x | 1.16x | 2.03x | 1.23x |
| 8 | 72.5% | 28.7 | 2.10x | 1.07x | 1.86x | 1.17x |

`distilgpt2 -> gpt2-xl` on AMD EPYC 7763 (c = 0.093, baseline 4.12 tok/s):

| K | acceptance | target forwards | verification cost | measured speedup | formula, `c*(K+1)+1` | with measured verification cost |
|---|---|---|---|---|---|---|
| 1 | 64.9% | 58.6 | 1.96x | 0.77x | 1.39x | 0.77x |
| 2 | 63.1% | 47.5 | 2.76x | 0.69x | 1.59x | 0.67x |
| 3 | 60.9% | 44.3 | 2.75x | 0.70x | 1.61x | 0.71x |
| 4 | 67.0% | 37.2 | 2.88x | 0.81x | 1.79x | 0.78x |
| 6 | 60.7% | 39.9 | 2.90x | 0.67x | 1.49x | 0.69x |
| 8 | 61.7% | 37.7 | 3.45x | 0.62x | 1.40x | 0.60x |

The last column keeps the formula's expected tokens per round and prices the
round from measured costs: K+1 draft forwards plus one timed verification.
Across the 18 settings of run 3 it is within 0.09x of the measured speedup
(mean gap 0.04x); the idealized formula is off by 0.40x to 0.97x. So the
paper's analysis holds here once verification is priced at what it costs on
the machine, and whether the method wins comes down to how expensive a
multi-position forward is on that CPU.

```bash
python experiment.py --draft gpt2 --target gpt2-xl --Ks 1 2 3 4 6 8 --max-new-tokens 96 --repeats 10 --output results/hosted_cpu/experiment_gpt2_gpt2-xl.json
```

Files: run 3 is in [`results/hosted_cpu/`](results/hosted_cpu) and runs 1 and 2
in its `run1/` and `run2/` folders, one JSON per pair with every individual
timing and a `machine_*.txt` with the runner's CPU. Runs 1 and 2 predate the
verification timing. The workflow is `.github/workflows/experiments.yml`.

Sampling correctness on the same runners: 1000 samples from the speculative
decoder (uncached and KV-cached) are as close to the target's exact next-token
distribution as 1000 samples drawn from the target itself, total variation
0.361 and 0.364 against a sampling-noise yardstick of 0.385, while the draft
model alone is at 0.517 (`verify_lossless_1000.txt`).

An earlier laptop run with `distilgpt2 -> gpt2` is kept in
[`results/experiment_cpu.json`](results/experiment_cpu.json). That draft is
only 1.7x cheaper than its target (c = 0.595) and the run was slower than the
baseline at every K (0.47x to 0.68x).

The paper's estimate is `(1-alpha**(K+1))/((1-alpha)*(c*K+1))`. The cached
implementation here runs one additional draft forward per round to keep its
cache complete, so `experiment.py` reports `c*(K+1)+1` in the denominator as
its prediction and saves the paper's own value next to it. Both are idealized:
verification cost, prefill, sampling and Python overhead also affect latency.

The cost ratio is measured by timing single-token cached forwards of the two
models alternately and taking the minimum of 20 repeats each, so warm-up and
machine drift do not favour whichever model is timed first.

### On a GPU

The same sweep on a Google Colab GPU (96 new tokens, temperature 0.7, 10
repeats per setting):

| Pair | dtype | Cost ratio c | Verification cost | Best speedup | Range over K = 1 to 8 |
|---|---|---|---|---|---|
| `distilgpt2 -> gpt2-xl` | float16 | 0.137 | 1.17x to 1.58x | 1.29x at K=4 | 1.03x to 1.29x |
| `distilgpt2 -> gpt2-large` | float16 | 0.181 | 1.17x to 1.28x | 1.24x at K=3 | 1.00x to 1.24x |
| `gpt2 -> gpt2-xl` | float16 | 0.259 | 1.13x to 1.24x | 1.09x at K=3 | 0.87x to 1.09x |
| `gpt2 -> gpt2-xl` | float32 | 0.252 | 1.12x to 1.31x | 1.12x at K=2 | 0.90x to 1.12x |

On the GPU, checking several drafted tokens costs 1.1x to 1.6x a single target
forward instead of the 1.6x to 3.5x measured on CPUs, and every pair has a
draft length that beats plain decoding. The gain is still well below the
paper's 2x to 3x. With acceptance between 0.60 and 0.75 and a draft only 4x to
7x cheaper than its target, the formula itself tops out at 1.3x to 1.5x for
these pairs, and the prediction using the measured verification cost is within
0.15x of every measured value. Reaching the paper's figures needs a draft that
is both much cheaper and accepted more often, which these GPT-2 checkpoints do
not provide.

These numbers are the printed output of one Colab session, kept in
[`results/gpu_colab/`](results/gpu_colab). The session disconnected before the
notebook finished, so the per-run timings, the GPU model name and the GPU
greedy-output and sampling checks were not saved; the notebook
(`scripts/gpu_speculative_decoding.ipynb`) requests a T4.

## Distilling the draft

The cost model above says what limits the speedup for these pairs: the draft's
tokens are accepted only 60% to 75% of the time. The expected acceptance of a
drafted token is `1 - TV(p, q)`, the overlap between the target's distribution
`p` and the draft's `q`, so the draft can be trained for it directly. This
follows the idea of [DistillSpec](https://arxiv.org/abs/2310.08461): fine-tune
the draft to match the target's next-token distributions, then measure
acceptance again in the unchanged decoder.

What was run, all on GitHub's hosted CPU runners:

1. `distill_data.py` samples continuations of WikiText-103 training prompts
   from `gpt2-large` at temperature 0.7 and stores, for every position, the
   target's top 64 probabilities plus one bucket for the remaining mass (the
   top 64 hold 97% of it on average). Eight runners for 150 minutes each
   produced 21,776 sequences of 128 tokens; 64 were held out.
2. `distill_draft.py` fine-tunes `distilgpt2` on those distributions for 4,000
   steps (batch 8, learning rate 1e-4, AdamW), once minimising total variation
   and once minimising KL(p || q).
3. `compare_drafts.py` runs speculative decoding against `gpt2-large` with the
   original draft and both trained drafts on 100 WikiText-103 test prompts
   (16 prompt tokens, 96 new tokens, K=4), from the same seed per prompt, and
   reports bootstrap 95% intervals and paired differences.

Training, measured on the 64 held-out sequences (bucketed `1 - TV`, an upper
estimate of acceptance):

| Loss | Steps | Minutes | Before | After |
|---|---|---|---|---|
| Total variation | 4,000 | 214 | 0.645 | 0.684 |
| KL(p \|\| q) | 4,000 | 240 | 0.645 | 0.671 |

Sampling at temperature 0.7, the setting the drafts were trained for:

| Draft | Acceptance | Tokens per target forward | Speedup vs plain decoding | Acceptance vs original | Speedup vs original |
|---|---|---|---|---|---|
| Original `distilgpt2` | 0.623 [0.611, 0.634] | 2.37 [2.32, 2.43] | 0.91x [0.89, 0.93] | | |
| Trained on total variation | 0.665 [0.651, 0.679] | 2.55 [2.48, 2.62] | 0.97x [0.94, 0.99] | +0.042 [+0.025, +0.061] | +0.06 [+0.03, +0.09] |
| Trained on KL | 0.649 [0.637, 0.663] | 2.47 [2.42, 2.53] | 0.94x [0.92, 0.96] | +0.026 [+0.012, +0.043] | +0.03 [+0.01, +0.06] |

Greedy decoding (temperature 0) with the same three drafts:

| Draft | Acceptance | Tokens per target forward | Speedup vs plain decoding | Acceptance vs original | Speedup vs original |
|---|---|---|---|---|---|
| Original `distilgpt2` | 0.749 [0.729, 0.770] | 2.91 [2.80, 3.02] | 1.10x [1.06, 1.15] | | |
| Trained on total variation | 0.792 [0.772, 0.813] | 3.15 [3.04, 3.29] | 1.19x [1.15, 1.24] | +0.043 [+0.035, +0.050] | +0.09 [+0.07, +0.10] |
| Trained on KL | 0.790 [0.771, 0.810] | 3.15 [3.04, 3.28] | 1.19x [1.14, 1.23] | +0.041 [+0.032, +0.050] | +0.08 [+0.06, +0.10] |

What this shows:

- **Training the draft raises acceptance, and the interval excludes zero** for
  both losses in both settings. The total-variation draft gains 4.2 points
  when sampling and 4.3 when greedy, and beats the original draft on 64 of 100
  prompts when sampling and 85 of 100 when greedy.
- **The held-out estimate carried over to the decoder.** Training moved
  bucketed `1 - TV` by +0.039; measured acceptance moved by +0.042.
- **Total variation is the better loss for sampling** (+0.042 against +0.026
  for KL), which is the quantity acceptance depends on. Under greedy decoding
  the two are level.
- **The output is unchanged.** Greedy output was identical to the target's for
  every prompt and every draft, so the trained draft changes speed only.
- **The speedup moves with it but stays small.** Greedy decoding goes from
  1.10x to 1.19x. Sampling goes from 0.91x to 0.97x, which is still slower
  than plain decoding on this runner (Intel Xeon Platinum 8573C): the draft is
  the same size as before, so the verification cost measured above is
  untouched, and four points of acceptance do not cover it.

### Training on text sampled from the draft

DistillSpec's main recommendation is to take the training text from the draft
instead of the target. `distill_data.py --sample-from distilgpt2` does that:
the draft samples each continuation and the target only scores it. Sampling
is about twice as fast this way, so the same eight runners produced 39,888
sequences in 120 minutes each. Training was otherwise identical (4,000 steps,
batch 8, learning rate 1e-4), and the comparison ran the original draft, both
new drafts and the total-variation draft from the run above on the same 100
held-out prompts and seeds.

Sampling at temperature 0.7:

| Draft | Acceptance | Tokens per target forward | Acceptance vs original |
|---|---|---|---|
| Original `distilgpt2` | 0.621 [0.609, 0.633] | 2.37 [2.32, 2.42] | |
| Target-sampled text, total variation (run above) | 0.663 [0.649, 0.677] | 2.55 [2.48, 2.61] | +0.042 [+0.025, +0.061] |
| Draft-sampled text, total variation | 0.655 [0.642, 0.668] | 2.49 [2.43, 2.55] | +0.034 [+0.017, +0.051] |
| Draft-sampled text, KL | 0.625 [0.610, 0.641] | 2.37 [2.30, 2.44] | +0.004 [-0.014, +0.023] |

Greedy decoding:

| Draft | Acceptance | Tokens per target forward | Acceptance vs original |
|---|---|---|---|
| Original `distilgpt2` | 0.749 [0.729, 0.770] | 2.91 [2.80, 3.02] | |
| Target-sampled text, total variation (run above) | 0.792 [0.772, 0.813] | 3.15 [3.04, 3.29] | +0.043 [+0.035, +0.050] |
| Draft-sampled text, total variation | 0.783 [0.763, 0.805] | 3.10 [2.97, 3.23] | +0.034 [+0.026, +0.042] |
| Draft-sampled text, KL | 0.784 [0.764, 0.805] | 3.11 [2.99, 3.24] | +0.035 [+0.027, +0.042] |

What this shows:

- **Draft-sampled text did not beat target-sampled text here**, with nearly
  twice the data. Paired against the earlier draft, the new total-variation
  draft is 0.009 lower when sampling (interval -0.026 to +0.010, so not
  distinguishable) and 0.009 lower when greedy (interval -0.015 to -0.003, a
  small real deficit). The paper's recommendation is not reproduced at this
  scale.
- **The held-out estimate overstated the gain this time.** On held-out
  draft-sampled text, bucketed `1 - TV` rose from 0.688 to 0.738 (+0.050), but
  acceptance in the decoder rose by +0.034. The text committed during
  speculative decoding follows the target's distribution, and the draft only
  leaves it for at most K tokens at a time, so draft-sampled sequences of 112
  tokens over-represent contexts the decoder rarely reaches. With
  target-sampled text the estimate (+0.039) and the measurement (+0.042)
  agreed.
- **The loss matters more than the data source when sampling.** KL on
  draft-sampled text gave no measurable gain at temperature 0.7 (+0.004,
  interval includes zero), while total variation gave +0.034 on the same
  data. Under greedy decoding the two are level again.
- **Acceptance reproduced across machines.** The original draft and the
  earlier trained draft were measured again on a different runner (AMD EPYC
  7763) and came out at 0.621 and 0.663 when sampling against 0.623 and 0.665
  before, and identical to three decimals when greedy. Greedy output matched
  the target's for every prompt and draft.
- **Speed is machine-dependent, as in the cost model above.** On this slower
  runner every draft was below plain decoding (0.67x for the original, 0.73x
  and 0.75x for the two total-variation drafts when sampling; 0.81x, 0.89x
  and 0.91x when greedy), so the trained drafts are faster than the original
  draft but not faster than no draft.

Files for this run are in
[`results/distill_draft_sampled/`](results/distill_draft_sampled); `earlier_tv`
in them is the target-sampled draft.

Differences from DistillSpec, and limits of these runs:

- The draft-sampled text comes from the original draft once, before
  training. The paper regenerates it from the draft as it trains, which is
  not done here.
- The target's distribution is stored as its top 64 probabilities plus a rest
  bucket, not the full vocabulary.
- One training run per loss and data source, one target/draft pair, and a
  budget of 4,000 CPU steps. The acceptance curve was flattening by the
  end (0.682 at step 3,000, 0.684 at step 4,000) under a learning rate that
  decays to zero, so this does not say what a longer or larger run would
  reach. The paper reports 10% to 45% speedups over standard speculative
  decoding; the better of these runs measured 6% (sampling) and 8% (greedy).

The training logs, per-prompt results and summaries are in
[`results/distill/`](results/distill). To reproduce, dispatch
`.github/workflows/distill.yml`, or run the three scripts in order:

```bash
python distill_data.py --target gpt2-large --count 512 --output distill_data/shard0.npz  # add --sample-from distilgpt2 for draft-sampled text
python distill_draft.py --data distill_data/shard0.npz --student distilgpt2 --loss tv --output distilled_draft
python compare_drafts.py --target gpt2-large --drafts base=distilgpt2 tv=distilled_draft --count 50
```

## Tuning knobs

- `--K` — draft length. Higher `K` means more tokens per accepted round but more
  wasted draft work when a rejection comes early. The sweet spot depends on the
  draft/target speed ratio and their agreement.
- `--temperature` — `0` is greedy (outputs identical to the baseline);
  higher values sample more diversely.
- `--draft` / `--target` — any two causal-LM checkpoints that **share a
  tokenizer** (the acceptance test compares token-level probabilities).

## Scope and validation

The implementation supports batch size one and a fixed number of generated
tokens (it does not stop at EOS). Both checkpoints must share token-to-ID
mappings; the benchmark checks this before generation. Probability arithmetic
uses fp32, including when model weights use lower precision. Numerical
roundoff can still affect comparisons between different forward-pass shapes.

`verify_lossless.py` runs greedy checks on both cached and reference paths and
an empirical first-token distribution check (both paths) on real checkpoints.
It needs the two models in the local cache or network access, and exits with a
short message instead of a traceback when it has neither. The output of a
`--samples 1000` run is in `results/hosted_cpu/verify_lossless_1000.txt`; at
that size the speculative samples sit within sampling noise of the target and
clearly apart from the draft. The statistically sharp check is the offline
joint test.
For fast offline regression tests, run from this folder:

```bash
python -m pytest tests -q
```

The offline tests use a small deterministic causal model to exercise cache
cropping, full and partial acceptance, rejection, and output boundaries. They
also compare sampled frequencies against a known distribution, and check the
joint distribution of 3-token continuations from prefix-dependent toy models
against the exact target distribution (chi-square), on both the uncached and
the KV-cached path; no weights or API calls are needed. KV caching avoids recomputing past keys and values, but
attention still reads the growing history.
