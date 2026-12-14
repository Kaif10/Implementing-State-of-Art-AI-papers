# Speculative Decoding — from scratch, end to end

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of Speculative_Decoding](media/terminal-demo.gif)

Screen recording of this implementation (Hugging Face / distilgpt2 -> gpt2 (CPU)), at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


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
| `tests/` | Offline tests on toy models: greedy equivalence, cache cropping, and the multi-token joint distribution against the exact target distribution. |
| `results/` | Raw output of the runs reported below. |

## Setup

```bash
cd Speculative_Decoding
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

Demo command (same small pair, CPU is enough): greedy decoding,
so it prints the two identical texts, `outputs identical: True` (the measured
`torch.equal` result), the acceptance rate, the target forward passes saved,
and the measured speedup. It times each method once, so its speedup figure is
noisier than the repeated measurement in `experiment.py`.

```bash
python benchmark.py --max-new-tokens 64 --K 4 --temperature 0
```

## Results: measured vs the paper's formula

`experiment.py` on a GitHub-hosted runner, **CPU only**:

- Hardware: AMD EPYC 7763, 4 vCPUs (2 torch threads), 16 GB RAM, Linux;
  torch 2.5.1+cpu, float32.
- 96 new tokens, temperature 0.7, one prompt, 3 timed repeats per setting
  after a warm-up run (median time, mean acceptance), KV-cached.
- Each pair ran on its own runner, so compare speedups within a row, not
  tokens per second across rows.

| draft -> target | cost ratio c | acceptance | baseline tok/s | best measured speedup |
|---|---|---|---|---|
| `gpt2 -> gpt2-xl` | 0.091 | 67% to 80% | 4.77 | 1.40x at K=6 |
| `distilgpt2 -> gpt2-large` | 0.158 | 64% to 72% | 6.72 | 0.85x at K=2 |
| `distilgpt2 -> gpt2-xl` | 0.095 | 57% to 66% | 4.29 | 0.76x at K=4 |

**`gpt2 -> gpt2-xl` is faster than plain decoding at K = 2, 3, 4, 6 and 8,
peaking at 1.40x with K = 6.** Full sweep for that pair:

| K | acceptance | target forwards | tok/s | measured speedup | predicted, `c*(K+1)+1` | paper formula, `c*K+1` |
|---|---|---|---|---|---|---|
| 1 | 67.8% | 57.7 | 4.15 | 0.87x | 1.42x | 1.54x |
| 2 | 66.9% | 45.3 | 4.79 | 1.01x | 1.67x | 1.79x |
| 3 | 72.3% | 37.3 | 5.68 | 1.19x | 1.93x | 2.06x |
| 4 | 73.9% | 32.7 | 5.70 | 1.20x | 2.06x | 2.19x |
| 6 | 80.4% | 24.7 | 6.66 | 1.40x | 2.44x | 2.59x |
| 8 | 70.5% | 31.7 | 4.85 | 1.02x | 1.79x | 1.88x |

```bash
python experiment.py --draft gpt2 --target gpt2-xl --Ks 1 2 3 4 6 8 --max-new-tokens 96 --repeats 3 --output results/hosted_cpu/experiment_gpt2_gpt2-xl.json
```

What the three pairs show:

- **The speedup depends on acceptance, not only on a cheap draft.** Both
  `gpt2-xl` pairs have a draft about 11x cheaper than the target (c near 0.09),
  but `distilgpt2` gets 57% to 66% of its tokens accepted against
  67% to 80% for `gpt2`, and it is slower than the baseline at every K.
- **Measured speedup is below the formula at every setting.** The formula
  assumes the target verifies K+1 positions for the price of one single-token
  forward. That holds on hardware with idle parallel compute; on two CPU
  threads a K+1 position forward costs more than a single one. These runs do
  not separate that cost from sampling and Python overhead.
- **The mechanism is visible in every run:** target forward passes drop from
  96 to between 24.7 and 60.0.

The paper reports 2x to 3x with a draft far smaller than its target on
accelerators. These runs do not reach that: they are small GPT-2 checkpoints on
a CPU, and the best case here is 1.40x.

Every timing is in [`results/hosted_cpu/`](results/hosted_cpu), one JSON per
pair, with the runner's CPU and memory in the `machine_*.txt` files. The
workflow that produced them is `.github/workflows/experiments.yml`.

Output correctness on the same runner:

- Greedy decoding returned exactly the target model's own output for all
  three pairs (`benchmark_*.txt`, `outputs identical: True`).
- With sampling, 1000 samples from the speculative decoder (uncached and
  KV-cached) are as close to the target's exact next-token distribution as
  1000 samples drawn from the target itself: total variation 0.361 and 0.364
  against a sampling-noise yardstick of 0.385, while the draft model alone is
  at 0.517 (`verify_lossless_1000.txt`).

An earlier run on a laptop CPU with `distilgpt2 -> gpt2` is kept in
[`results/experiment_cpu.json`](results/experiment_cpu.json). That draft is
only 1.7x cheaper than its target (c = 0.595) and the run was slower than the
baseline at every K (0.47x to 0.68x), which is what the formula predicts for a
draft that close in cost.

The paper's estimate is `(1-alpha**(K+1))/((1-alpha)*(c*K+1))`. The cached
implementation here runs one additional draft forward per round to keep its
cache complete, so `experiment.py` reports `c*(K+1)+1` in the denominator as
its prediction and saves the paper's own value next to it. Both are idealized:
verification cost, prefill, sampling and Python overhead also affect latency.

The cost ratio is measured by timing single-token cached forwards of the two
models alternately and taking the minimum of 20 repeats each, so warm-up and
machine drift do not favour whichever model is timed first.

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
