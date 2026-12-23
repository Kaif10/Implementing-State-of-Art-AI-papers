# SkillOpt — a minimal, honest reimplementation

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of skillopt](media/terminal-demo.gif)

Screen recording of this implementation (OpenAI / gpt-4o-mini), at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


A small Python implementation of the core idea in Microsoft's **SkillOpt**
paper, runnable fully locally with an open-source LLM:

> **SkillOpt: Executive Strategy for Self-Evolving Agent Skills**
> Yang et al., Microsoft Research (with SJTU, Tongji, Fudan), arXiv:2605.23904.
> Official code: https://github.com/microsoft/SkillOpt

This is **not** the official implementation. It's a clean-room, from-the-paper
reimplementation of the central mechanism, written to be readable end to end.
Where the paper has machinery this version doesn't, that's called out below
under [What this leaves out](#what-this-leaves-out).

---

## The one idea

> **The skill document is the parameter.**

You have a *frozen* language model — its weights never change. The thing you
train instead is a short piece of natural-language guidance (a "skill"). You
train it the same way you'd train weights:

| Weight training            | SkillOpt (text-space training)                          |
| -------------------------- | ------------------------------------------------------- |
| forward pass               | **rollout** — run the model on a batch, score answers   |
| gradient                   | **reflection** — an optimizer model reads the mistakes and writes edits |
| gradient step              | **edit** — apply a few add/delete/replace edits to the skill |
| learning rate              | **edit budget** — the max number of edits per step      |
| early stopping / val check | **validation gate** — keep an edit only if held-out score strictly improves |
| epochs, batches            | epochs, batches                                         |

The trained skill is a plain Markdown file (`best_skill.md`) you hand to the
model unchanged at deployment — **zero extra model calls at inference time.**

---

## The training loop (`skillopt/optimizer.py`)

Each step does four things, following the loop the paper describes (simplified;
see [What this leaves out](#what-this-leaves-out)):

1. **Roll out** — run the frozen agent on a batch of training questions with
   the current skill; score each answer right/wrong.
2. **Reflect** — show the optimizer model the failures (and some successes) and
   ask for a few bounded edits. Recently-rejected edits are shown too, so it
   doesn't repeat them (the paper's *rejected-edit buffer*).
3. **Edit** — apply at most `learning_rate` operations to a *copy* of the skill.
4. **Gate** — score the copy on a held-out validation set. Keep it **only if it
   strictly beats** the current skill's validation score; otherwise discard it
   and remember it as a bad edit.

Repeat over several epochs. Because the gate is strict, the current skill is
always the best-validation skill; it is saved as the artifact.

---

## Quick start

### Local open-source model — no API key (the default)

```bash
pip install -r requirements.txt
python train.py                    # downloads Qwen2.5-1.5B-Instruct (~3 GB) on first run
python evaluate.py best_skill.md
```

This runs the whole loop end to end against a real, frozen open-source model
(`Qwen/Qwen2.5-1.5B-Instruct` by default — pass `--model` for any HF causal LM
with a chat template). It prints the training trace, the learned skill, a
held-out before/after comparison, and writes `best_skill.md`. Validation selects
edits; a separate test split measures the final result. Runs on CPU,
CUDA, or Apple Silicon (auto-detected). The local backend decodes greedily, so
its runs are reproducible on a given machine and library version.

Steps with nothing to do are printed too: `no failures -> skip` when the batch
was already correct, and `no usable edit proposed -> skip` when the optimizer
returned no valid operation.

```bash
python -m pip install pytest
python -m pytest tests -q
```

Install `pytest` for the offline logic tests. The local-model integration test
is opt-in: set `RUN_MODEL_TESTS=1` before running pytest; it may download model
weights. Default test runs make no model or API calls.

### Frozen OpenAI model via the API

```bash
export OPENAI_API_KEY=...          # PowerShell: $env:OPENAI_API_KEY = "..."
python train.py --backend openai --model gpt-4.1-mini
python evaluate.py best_skill.md --backend openai --model gpt-4.1-mini
```

The OpenAI backend sends `temperature=0` and a fixed `seed`. The API only
promises best-effort determinism for that, so repeated runs can propose
different edits and end at different scores.

`evaluate.py` rebuilds the training run's train/validation/test splits and
draws its questions as one more split after them, so they are disjoint from
everything the skill was trained or selected on. If you trained with a
non-default `--seed`, `--train-size`, `--val-size` or `--test-size`, pass the
same values to `evaluate.py`.

Either way, the model's weights are never touched - only the skill document
changes.

---

## The built-in task

`NumberFormattingTask` asks easy arithmetic questions ("What is 15 percent of
320?") but the *correct* answer must follow three "house rules" a fresh model
can't guess:

1. round to exactly two decimal places,
2. prefix with `USD `,
3. write negatives in parentheses (`(USD 38.00)`).

A model with no skill gets these wrong; SkillOpt has to *discover the rules from
the model's mistakes* and write them into the skill. That makes the skill
responsible for any accuracy gain. Training reports the measured before/after
test scores for the selected model.
The generated train, validation, and test splits contain distinct questions.

Swap in your own task by providing `generate(n, seed) -> [Example]` and
`grade(predicted, gold) -> bool` (see `skillopt/task.py`).

---

## Results

One run with the OpenAI backend, `gpt-4o-mini` as both the frozen agent and the
optimizer, starting from an empty skill (24 train / 20 validation / 40 test
questions, 2 epochs, batch size 8, seed 0):

```bash
python train.py --backend openai --model gpt-4o-mini --train-size 24 --val-size 20 \
    --test-size 40 --epochs 2 --batch-size 8 --seed 0 \
    --out results/best_skill.md --results results/train_results.json
python evaluate.py results/best_skill.md --backend openai --model gpt-4o-mini \
    --seed 0 --train-size 24 --val-size 20 --test-size 40 --eval-size 100
```

| Split (exact-match accuracy, 95% Wilson interval) | No skill | Trained skill |
| ---------------------------------------- | -------- | ------------- |
| validation, 20 questions (used by the gate) | 0.000 [0.00, 0.16] | 0.950 [0.76, 0.99] |
| test, 40 questions (`train.py`)          | 0.000 [0.00, 0.09] | 0.950 [0.83, 0.99] |
| fresh evaluation, 100 questions (`evaluate.py`) | 0.000 [0.00, 0.04] | 0.980 [0.93, 0.99] |

The intervals do not overlap on any split. Per-question results were not saved
for this run, so there is no paired test; the intervals come from the counts.

The trace had 6 steps: 2 accepted, 3 rejected by the validation gate, and 1
skipped because the batch had no failures. The first proposal ("Always state the
answer in USD format." and two similar lines) scored 0.000 on validation and was
rejected; the next one spelled the format out and was accepted at 0.750. The
learned skill (`results/best_skill.md`):

```
- Always format the answer as 'USD <amount>.00'.
- For negative results, format as '(USD <amount>.00)'.
- Ensure all numerical answers are rounded to two decimal places.
- Always round the final result to the nearest cent before formatting.
- When calculating percentages, ensure to multiply the base value by the percentage and round the result.
```

Everything above is copied from `results/`: `train_log.txt` (console output),
`train_results.json` (config, per-step trace, accuracies), `best_skill.md`, and
`eval_log.txt`. This is a single run on a toy task whose rules are easy to
state, so read it as the mechanism working, not as a benchmark; API runs are
not exactly repeatable (see above).

There are no local-backend results: the default 1.5B model does not fit the
8 GB development machine, and the 0.5B model that does fit is too weak an
optimizer for this task (in a trial it proposed no valid edit, so the skill
stayed empty).

Demo command (at most 67 short API calls; prints the start accuracy, each
proposed edit with ACCEPT/reject, and the final test accuracy):

```bash
python train.py --backend openai --model gpt-4o-mini --train-size 12 --val-size 8 \
    --test-size 10 --epochs 1 --batch-size 4
```

---

## Files

```
skillopt/
  config.py      training knobs (epochs, batch size, learning rate, gate sizes)
  skill.py       the skill document: bounded add/delete/replace edits, render, save/load
  task.py        the task interface + the built-in NumberFormattingTask
  backends.py    the two models: HuggingFaceBackend (local open-source LLM) and OpenAIBackend (API)
  optimizer.py   the SkillOpt loop: rollout -> reflect -> edit -> gate
train.py         end-to-end: split data, train, report, save best_skill.md
evaluate.py      score a saved skill on a fresh test set (no-skill vs skill)
results/         logs, trace and skill from the run reported under Results
tests/           offline logic tests (scripted backends; no model or API calls)
```

---

## How this maps to the paper, term by term

Each row names the closest piece of this code. These are simplified analogues,
not line-by-line ports of the official implementation.

| Paper term                        | Here                                                            |
| --------------------------------- | --------------------------------------------------------------- |
| skill document = parameter        | `SkillDocument` — a list of guidance lines (`skill.py`)         |
| frozen agent                      | `Backend.answer(...)` — weights never change                    |
| separate optimizer model          | `Backend.propose_edits(...)`                                    |
| scored rollouts                   | `SkillOpt._rollout(...)`                                        |
| bounded add/delete/replace edits  | `SkillDocument.apply(operations, max_edits)`                    |
| textual learning-rate budget      | `config.learning_rate` (max edits per step)                     |
| held-out validation gate          | accept edit iff `candidate_val > working_val` (`optimizer.py`)  |
| rejected-edit buffer              | `rejected` list (last 10 summaries) fed back into the reflection prompt |
| epoch-wise slow / meta update     | not implemented; only a `meta_notes` log of accepted edits is fed back |
| deployable `best_skill.md`        | `SkillDocument.save(...)`; no extra inference calls         |

---

## What this leaves out

To stay minimal and readable, this implementation deliberately simplifies parts
of the paper. Being honest about the gaps:

- **No "slow/meta update."** The paper describes an epoch-wise slow/meta
  update with an optimizer-side meta-skill memory. Here there is only a
  `meta_notes` log of accepted edits plus the rejected-edit buffer, both pasted
  into the reflection prompt; nothing is updated per epoch and there is no
  separate meta-skill that is itself optimized.
- **One task, exact-match grading.** The paper spans six benchmarks, seven
  models, and three execution harnesses (direct chat, Codex CLI, Claude Code).
  This ships one self-contained demo task with exact-match scoring. The
  `Backend` / task interfaces are where you'd plug in real benchmarks and agent
  harnesses.
- **No agentic execution harness.** The agent here just answers a prompt. The
  paper also trains skills inside tool-using agent loops.
- **Small local models are noisy optimizers.** The reflection step asks the
  model to emit JSON edit operations; a 1.5B model occasionally produces
  malformed JSON. That is handled gracefully (an unparseable proposal is a
  no-op step, never a crash), but it means more steps get wasted than with a
  frontier API model. Use `--backend openai` or a larger `--model` for a
  stronger optimizer.
- **Reported numbers are this demo's, not the paper's.** The paper reports
  ~+19–25 point average gains across its grid. Gains here are specific to the
  toy task and the model you pick, and only show the *mechanism* working.

The goal is a faithful, legible skeleton of the algorithm — small enough to read
in one sitting — not a benchmark-grade reproduction.
