# s1: Budget Forcing for Test-Time Scaling

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of S1_Test_Time_Scaling](media/terminal-demo.gif)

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
cd S1_Test_Time_Scaling
python -m venv .venv
source .venv/bin/activate                   # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Ask one question, forcing the model to think harder (inject "Wait" 4 times):
python run.py --num-ignore 4 --show-thinking "How many r's are in 'strawberry'?"

# Watch accuracy/behavior change as you scale test-time compute:
python demo.py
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
results/            # raw JSON of the recorded demo run
tests/              # offline scripted tests
```

## Demo run (mechanism only)

The default reasoning model does not fit the 8 GB, CPU-only machine this was
developed on, so the recorded run uses a small **non-reasoning** stand-in,
`Qwen/Qwen2.5-0.5B-Instruct`, with a system prompt asking it to reason inside
`<think>` tags. It shows the control mechanism (each extra `num_ignore`
suppresses one more end of thinking and injects one more "Wait"); it is **not**
evidence about accuracy, and the stand-in simply repeats itself after "Wait".

Demo command:

```bash
python demo.py --model Qwen/Qwen2.5-0.5B-Instruct --system-prompt "Reason briefly inside <think> </think> tags, then give the final answer." --question "A shirt costs 12 dollars and a hat costs 9 dollars. How much do 1 shirt and 1 hat cost together?" --budgets 0 1 2 --max-thinking-tokens 160 --answer-max-tokens 40 --show-thinking --output results/demo_qwen0.5b_shirt_hat.json
```

Greedy decoding on cpu (float32); raw output including the full thinking text is in
[`results/demo_qwen0.5b_shirt_hat.json`](results/demo_qwen0.5b_shirt_hat.json):

| num_ignore | waits injected | thinking tokens | capped | answer |
|---|---|---|---|---|
| 0 | 0 | 20 | False | 21. |
| 1 | 1 | 45 | False | The total cost of 1 shirt and 1 hat is 21 dollars. |
| 2 | 2 | 70 | False | The total cost of 1 shirt and 1 hat is 21 dollars. |

The thinking text after the first "Wait" was: "I'm not sure what you mean by
"total cost". Could you please clarify your question or provide more context?",
and the second "Wait" produced the same sentence again. The paper notes that
suppressing the end of thinking too often can lead to repetitive loops; a model
this small gets there immediately.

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

From the repository root, `python -m pytest S1_Test_Time_Scaling/tests -q`
checks prompt construction, delimiter and EOS handling, single and repeated
extension, budget exhaustion, the answer cue, and invalid budgets using
scripted outputs without downloading a model. Install `pytest` alongside
the folder requirements. The demo illustrates budget control on one question;
use a held-out question set to measure accuracy versus compute.

`thinking_tokens` counts generated tokens, including suppressed delimiters;
it excludes the prompt and injected `Wait` text. Segment generation currently
reprocesses the accumulated prefix, so token count is not a latency measurement.
