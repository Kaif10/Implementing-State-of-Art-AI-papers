# s1: Budget Forcing for Test-Time Scaling

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of s1_budget_forcing](media/terminal-demo.gif)

Terminal recording of this implementation (Hugging Face / DeepSeek-R1-Distill-Qwen-1.5B (CPU)), captured on a GitHub-hosted runner because the model does not fit the development laptop. Pauses longer than three seconds are shortened; the run took 796 seconds. The command, source revision, timed capture and terminal output are saved in `media/`.


A tiny, honest reimplementation of the core inference-time idea from
**[s1: Simple Test-Time Scaling](https://arxiv.org/abs/2501.19393)** (Muennighoff et al., 2025).

> Test-time scaling is the defining theme of 2025: instead of making models
> bigger, you let them *think longer at inference*. The s1 paper's most elegant
> contribution is **budget forcing** — a ~20-line decoding trick that lets you
> dial a reasoning model's chain-of-thought longer or shorter, with **zero
> retraining**.

This folder implements exactly that, and runs it on a small open reasoning model
so you can watch it work on your own machine.

## The idea in two moves

A reasoning model wraps its chain-of-thought in a delimiter — for
DeepSeek-R1-Distill that's `<think> ... </think>`. Budget forcing intervenes on
that delimiter while decoding:

| Move | How | Effect |
|------|-----|--------|
| **Lengthen** | When the model emits `</think>` (or ends its turn while still thinking), *suppress it* and append the word **"Wait"**. | The model second-guesses itself and keeps reasoning. More compute. |
| **Shorten** | If thinking exceeds a token budget, *force* `</think>` plus the cue `Final Answer:` and make it answer now. | Caps compute. |

That's the whole paper's test-time trick. See `budget_forcing.py` — the logic
fits on one screen.

## Quickstart

```bash
cd s1_budget_forcing
python -m venv .venv
source .venv/bin/activate                   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Ask one question, forcing the model to think harder (inject "Wait" 4 times):
python run.py --num-ignore 4 --show-thinking "How many r's are in 'strawberry'?"

# Hold one question fixed and force more and more thinking:
python demo.py

# Measure accuracy on GSM8K at each thinking budget:
python evaluate.py --num-samples 50
```

First run downloads `DeepSeek-R1-Distill-Qwen-1.5B` (~3.5 GB). It runs on CPU,
Apple Silicon (MPS), or CUDA; the code auto-detects, and `--device` / `--dtype`
override it. Pass `--model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` if you have
the hardware.

Models with other delimiters need `--think-open` / `--think-close`. The paper's
own `simplescaling/s1.1-32B` encloses its thinking with `<|im_start|>think` and
`<|im_start|>answer` (paper, Appendix D), so it would be
`--think-open "<|im_start|>think" --think-close "<|im_start|>answer"`. That
combination has not been run here (a 32B model needs a large GPU).

## The knobs

- `--num-ignore N` — **lengthen**: how many times to suppress the end of
  thinking and inject "Wait". This is the primary test-time-scaling dial.
- `--max-thinking-tokens N` — **shorten**: hard cap on chain-of-thought length.
- `--sample` / `--temperature` / `--top-p` - decoding (defaults to greedy for
  reproducibility).
- `--system-prompt`, `--think-open`, `--think-close`, `--device`, `--dtype` -
  model plumbing. `run.py` also has `--wait-phrase` and `--answer-cue`.
- `--show-thinking` prints the chain of thought; `demo.py --output FILE` saves
  the raw results as JSON.

### Edge cases

- If the model ends its turn (EOS) while still thinking, that counts as an
  attempt to stop: with waits left it gets "Wait" like any other attempt;
  otherwise the delimiter and `Final Answer:` are appended for it.
- A "Wait" is only injected while thinking budget remains. `capped=True` means
  the budget ran out before the model, and any requested waits, had finished.
- If the model closes its thinking and then answers nothing, the answer is
  retried once with `Final Answer:` appended; a still-empty answer raises a
  `RuntimeWarning` instead of passing silently.
- The paper appends "Final Answer:" only optionally, and does not say what to do
  about EOS; the EOS handling and the empty-answer retry are this
  implementation's choices.

## Files

```
budget_forcing.py   # the core: BudgetForcer.generate() with the two moves
run.py              # CLI for a single question
demo.py             # holds a question fixed, scales up thinking, shows the effect
evaluate.py         # accuracy on GSM8K at each thinking budget
results/            # per-question evaluation output and the demo run
tests/              # offline scripted tests
```

## Results: accuracy against thinking budget

`evaluate.py` runs the first 50 GSM8K test questions through
`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` once per budget setting, greedy
decoding, float32 on a GitHub-hosted CPU runner. Every setting sees the same
50 questions, so rows can be compared question by question.

| setting | mean thinking tokens | accuracy | vs no forcing: fixed / broken | difference from no forcing | McNemar p |
|---|---|---|---|---|---|
| thinking capped at 32 tokens | 32 | 10/50 = 20% [11, 33] | 1 / 27 | -52 points [-66, -36] | < 0.001 |
| thinking capped at 64 tokens | 64 | 20/50 = 40% [28, 54] | 2 / 18 | -32 points [-48, -16] | < 0.001 |
| thinking capped at 128 tokens | 122 | 28/50 = 56% [42, 69] | 1 / 9 | -16 points [-28, -4] | 0.02 |
| thinking capped at 256 tokens | 164 | 34/50 = 68% [54, 79] | 0 / 2 | -4 points [-10, 0] | 0.50 |
| model stops on its own (no forcing) | 168 | 36/50 = 72% [58, 83] | baseline | | |
| end of thinking suppressed once (1 "Wait") | 255 | 40/50 = 80% [67, 89] | 5 / 1 | +8 points [0, +18] | 0.22 |
| suppressed twice (2 "Wait") | 333 | 38/50 = 76% [63, 86] | 4 / 2 | +4 points [-6, +14] | 0.69 |
| suppressed four times (4 "Wait"), partial | 1372 | 33/47 = 70% [56, 81] | 3 / 3 | 0 points [-11, +11] | 1.00 |

Brackets are 95% intervals: Wilson intervals on each accuracy, and a paired
bootstrap over questions on each difference. `python scripts/intervals.py`
(run from the repository root) recomputes them from the per-question files.

- **Shortening works as the paper describes.** Cutting thinking off early
  costs accuracy in step with the budget: 10, 20, 28 and 34 correct out
  of 50 at caps of 32, 64, 128 and 256 tokens, against 36 when the model stops
  on its own after 168 tokens on average. The loss is outside the noise at
  caps of 32, 64 and 128 tokens; at 256 tokens it is 2 questions and cannot
  be told apart from no cap.
- **Lengthening does not help this model on this task.** On 50 questions one
  "Wait" looked better (40 against 36 correct), so the two settings were re-run
  on 250 more questions. Over all 300 the unforced run gets 234 right
  (78.0%, interval 73 to 82) and the one-"Wait" run 232 (77.3%, interval 72
  to 82), from 171 and 243 thinking tokens on average. Forcing fixed 10
  questions and broke 12: a difference of -0.7 points with a 95% interval of
  -3.7 to +2.3 (exact McNemar p = 0.83). No measurable effect, and the
  50-question gap was chance.
- **Forcing harder costs far more compute for the same accuracy.** The
  four-"Wait" row is partial: its job hit the runner's time limit after 47
  questions, on which it fixed 3 and broke 3. In 25 of them the model was
  still thinking when the 2048-token budget ran out, at a mean of 1372
  thinking tokens. The paper notes that suppressing the end of thinking too
  often can push a model into repetitive loops.

So this run supports one half of budget forcing, that the thinking budget
controls accuracy on the way down, and does not reproduce the other half, that
forced extra thinking improves on the model's own stopping point. The paper
shows that gain for its own fine-tuned 32B model on competition maths, GPQA and
AIME; this is a 1.5B distilled model on grade-school arithmetic. None of the
paper's benchmarks is run here.

```bash
python evaluate.py --num-samples 50 --thinking-caps 32 64 128 256 --waits 0 1 2 4 --max-thinking-tokens 2048 --answer-max-tokens 1024 --output results/gsm8k.jsonl
```

Grading reads the last `\boxed{...}` in the answer and compares it to the
GSM8K answer as an exact fraction; an answer without a simple boxed value is
graded on its last number. Per-question output for every setting, including the full answer
text, is in [`results/gsm8k_r1-distill-1.5b/`](results/gsm8k_r1-distill-1.5b);
the 250-question extension is in its `paired/` folder. The settings ran as
separate jobs of `.github/workflows/experiments.yml` and `s1-paired.yml`.

An earlier run of this sweep allowed only 256 answer tokens, which cut half of
the unforced answers off before their final line and made forcing look far
better than it is (44% against 60%). The numbers above are from the re-run
with a 1024-token answer limit.

## Demo run

The recording at the top is `demo.py` with the same reasoning model: one
question, with the end of thinking suppressed 0, 1 and 2 times.

```bash
python demo.py --budgets 0 1 2 --max-thinking-tokens 2048 --answer-max-tokens 1024
```

| num_ignore | waits injected | thinking tokens | capped |
|---|---|---|---|
| 0 | 0 | 336 | False |
| 1 | 1 | 560 | False |
| 2 | 2 | 769 | False |

All three runs reach the same correct answer (1 loaf and 1 cake, 1 cup left
over), so this shows the control, not an accuracy gain: each extra `num_ignore`
suppresses one more end of thinking, injects one more "Wait", and the model
re-checks its work for a few hundred more tokens. The full thinking text of a
run with `--show-thinking` is in
[`results/demo_r1-distill-1.5b.json`](results/demo_r1-distill-1.5b.json).

## Honest scope

The s1 paper has **two** parts:

1. **s1K + SFT** — curating 1,000 high-quality reasoning traces and fine-tuning
   Qwen2.5-32B on them (a few GPU-hours).
2. **Budget forcing** — the inference-time trick above.

**This implementation covers (2) faithfully** and applies it to an off-the-shelf
open reasoning model, so it's runnable in a weekend on commodity hardware. It
does **not** retrain a model or reproduce the s1K dataset. Budget forcing is
model-agnostic; using a model that was already RL/SFT-trained to reason (like
R1-Distill) is what makes the "Wait" trick bite. If you want the full pipeline,
the authors' code is at <https://github.com/simplescaling/s1>.

## Citation

```bibtex
@article{muennighoff2025s1,
  title={s1: Simple test-time scaling},
  author={Muennighoff, Niklas and Yang, Zitong and Shi, Weijia and others},
  journal={arXiv preprint arXiv:2501.19393},
  year={2025}
}
```

## Offline checks

From the repository root, `python -m pytest s1_budget_forcing/tests -q`
checks prompt construction, delimiter and EOS handling, single and repeated
extension, budget exhaustion, the answer cue, and invalid budgets using
scripted outputs without downloading a model. Install `pytest` alongside
the folder requirements. They also cover the evaluation's answer parsing and
grading and the demo's summary table.

`thinking_tokens` counts generated tokens, including suppressed delimiters;
it excludes the prompt and injected `Wait` text. Segment generation currently
reprocesses the accumulated prefix, so token count is not a latency measurement.
