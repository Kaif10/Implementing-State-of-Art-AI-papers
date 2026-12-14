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

# A pair with a larger size gap (wants a GPU or Apple Silicon)
python benchmark.py --draft gpt2 --target gpt2-large --K 4 --temperature 0.7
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

One run of `experiment.py` on a laptop **CPU** (no GPU):

- Hardware: 12th Gen Intel Core i5-1235U (10 cores), 8 GB RAM, Windows 11;
  torch 2.5.1+cpu, float32, 10 threads.
- Pair: `distilgpt2` (draft) and `gpt2` (target), KV-cached.
- 96 new tokens, temperature 0.7, one prompt, 3 timed repeats per
  setting after a warm-up run (median time, mean acceptance).
- Measured cost ratio **c = 0.595** (draft 18.1 ms vs target
  30.4 ms per cached single-token forward).
- Autoregressive baseline: 26.78 tok/s.

```bash
python experiment.py --draft distilgpt2 --target gpt2 --Ks 1 2 3 4 5 6 8 --max-new-tokens 96 --temperature 0.7 --repeats 3 --seed 0 --output results/experiment_cpu.json
```

| K | acceptance | target forwards | tok/s | measured speedup | predicted, `c*(K+1)+1` | paper formula, `c*K+1` |
|---|---|---|---|---|---|---|
| 1 | 75.9% | 55.0 | 18.10 | 0.68x | 0.80x | 1.10x |
| 2 | 77.9% | 40.3 | 16.65 | 0.62x | 0.86x | 1.09x |
| 3 | 70.9% | 37.3 | 15.92 | 0.59x | 0.76x | 0.92x |
| 4 | 77.4% | 31.0 | 15.76 | 0.59x | 0.80x | 0.94x |
| 5 | 71.2% | 31.0 | 12.82 | 0.48x | 0.66x | 0.76x |
| 6 | 77.2% | 26.7 | 15.52 | 0.58x | 0.71x | 0.80x |
| 8 | 75.1% | 27.3 | 12.60 | 0.47x | 0.58x | 0.64x |

All numbers come from [`results/experiment_cpu.json`](results/experiment_cpu.json),
which also holds every individual timing.

**Speculative decoding is slower than the baseline here (0.47x to
0.68x), and the prediction agrees on the direction.** The draft is only about
1.7x cheaper than the target (c = 0.595), so with the K+1 draft forwards this
implementation pays per round the predicted speedup is below 1 at every K,
even with 71% to 78% of drafted tokens accepted (the paper's own formula is
marginally above 1 only at K = 1 and 2). The measured values are lower still.
The likely reason is the formula's assumption that the target verifies K+1
positions for the price of one single-token forward: that needs idle parallel
compute (a GPU at batch size 1), which a CPU that is already busy does not
have. This run does not isolate that cost from sampling and Python overhead. The method pays off when the draft is much cheaper than
the target and verification is nearly free, which this pair on this machine is
not. What the run does show is the mechanism: the number of target forward
passes drops from 96 to between 26.7 and 55.0.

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
short message instead of a traceback when it has neither. The output of a quick
`--samples 100` run on the same CPU is in `results/verify_lossless_cpu.txt`; at
that sample size the sampling half is only a smoke test (the tolerance is too
wide to separate the draft from the target), so use the default 4000 samples
for a meaningful check. The statistically sharp check is the offline joint test.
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
