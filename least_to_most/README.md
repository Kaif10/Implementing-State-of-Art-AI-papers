# Least-to-Most Prompting

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of least_to_most](media/terminal-demo.gif)

Screen recording of this implementation (OpenAI / gpt-4o-mini), at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


Paper: [Least-to-Most Prompting Enables Complex Reasoning in Large Language Models](https://arxiv.org/abs/2205.10625)

Chain of thought solves a problem in one pass, and tends to break when the test problem is harder than the demonstrations. Least-to-most prompting first decomposes the problem into simpler subproblems, then solves them in order, with every solved subproblem and its answer added to the prompt for the next one. This folder implements both stages with a small local model or the OpenAI API and grades them against a chain-of-thought baseline on the same items.

## Algorithmic flow (paper)

1) Decompose: turn the problem into an ordered list of subproblems, easiest first, ending with the original problem.
2) Solve the first subproblem with a few-shot prompt.
3) Append that subproblem and its answer to the prompt and solve the next one.
4) Repeat until the last subproblem; its answer is the final answer.
5) Baseline: chain of thought on the same items with the same model.

For last-letter concatenation the list `"a, b, c, d"` is decomposed into the prefixes `"a, b"`, `"a, b, c"`, `"a, b, c, d"`. Each step only has to append one letter to the previous result. The demonstrations use lists of 2-3 words and the test lists are longer, which is the paper's length-generalization setting.

## Exceptions in this repo

- Runs a local Hugging Face model (`Qwen/Qwen2.5-1.5B-Instruct`, the default backend) or an OpenAI chat model (`--backend openai`, default `gpt-4o-mini`) instead of the paper's Codex / GPT-3 models, as a chat request rather than a plain completion prompt.
- Last-letter decomposition is computed in code, not by the model. The paper uses a few-shot prompt for it, but the mapping from a list to its prefixes is deterministic. The prefixes start at two words, the base case of the solving demonstrations.
- Last-letter words come from a fixed 29-word pool in the script rather than a large vocabulary, so `--n-words` is capped at 29.
- If a last-letter step produces no parsable result, that step is counted as a miss and left out of the context, so the next step builds on the last good partial result. If the final step is unparsable the item is graded wrong. Misses are reported in the summary.
- GSM8K uses two separate prompts (decompose, then solve one subquestion per call) with two hand-written exemplars; the paper uses a single-pass prompt for this dataset. If no subquestion list can be parsed, the original question is used as the only subproblem and the fallback is counted and reported.
- Of the paper's three tasks, SCAN is not implemented.
- Greedy decoding only.

## Results

<!-- RESULTS -->
All runs: `gpt-4o-mini`, greedy (temperature 0), seed 0, same items for both methods, 2026-11-14.

Last-letter concatenation, 50 lists per length. Demonstrations have 2-3 words.

| Words in list | Chain of thought | Least-to-most | Difference | Only CoT right / only least-to-most right | McNemar p |
| --- | --- | --- | --- | --- | --- |
| 4 | 49/50 = 98% [90, 100] | 49/50 = 98% [90, 100] | 0 points [-6, +6] | 1 / 1 | 1.00 |
| 8 | 35/50 = 70% [56, 81] | 38/50 = 76% [63, 86] | +6 points [-12, +24] | 8 / 11 | 0.65 |
| 12 | 16/50 = 32% [21, 46] | 33/50 = 66% [52, 78] | +34 points [+14, +54] | 7 / 24 | 0.003 |

Brackets are 95% intervals: Wilson intervals on each accuracy, and a paired bootstrap over questions on each difference. `python scripts/intervals.py` (run from the repository root) recomputes all of them from the per-example files.

Both methods lose accuracy as the lists get longer than the demonstrations; least-to-most loses much less, which is the paper's length-generalization claim. Only the 12-word gap is outside the noise: its interval excludes zero. At 8 words the two methods cannot be told apart (the interval runs from -12 to +24 points), and at 4 words both are at the ceiling. Every answer was parsable (0 misses for either method).

```bash
python least_to_most.py --backend openai --task last_letter --n-words 4 8 12 --num-samples 50 --seed 0 --workers 16 --output results/last_letter_gpt-4o-mini.jsonl
```

GSM8K test, 100 questions (shuffled with seed 0):

| Chain of thought | Least-to-most | Difference | Only CoT right / only least-to-most right | McNemar p |
| --- | --- | --- | --- | --- |
| 90/100 = 90% [83, 94] | 89/100 = 89% [81, 94] | -1 point [-7, +5] | 5 / 4 | 1.00 |

No gain on GSM8K with this model: the questions need few steps and `gpt-4o-mini` is already near its ceiling with chain of thought. The paper also reports only a small GSM8K improvement. The decomposition produced a parsable list for all 100 questions (0 fallbacks, 3.7 subquestions on average).

```bash
python least_to_most.py --backend openai --task gsm8k --num-samples 100 --seed 0 --workers 16 --output results/gsm8k_gpt-4o-mini.jsonl
```

Per-example rows: `results/last_letter_gpt-4o-mini.jsonl`, `results/gsm8k_gpt-4o-mini.jsonl`. No local-model (Qwen) run is reported.
<!-- /RESULTS -->

## Run the code

1) Install deps

```bash
python -m venv .venv
# PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

2) Choose a backend

- Local model (default): nothing to set. The first run downloads the ~3 GB Qwen model.
- OpenAI API: add `--backend openai` to any command below and set the key first. torch is not needed on this path (`pip install openai datasets` is enough).

```powershell
$env:OPENAI_API_KEY="sk-..."
```

3) One example, every stage printed

```bash
python least_to_most.py --demo --n-words 6
python least_to_most.py --backend openai --demo --n-words 8 --seed 2
```

Prints the decomposition, each subproblem's answer, the chain-of-thought output for the same list, and both final answers marked correct or incorrect. `--demo --task gsm8k` does the same for one hand-written word problem.

4) Length sweep: CoT vs least-to-most on last-letter concatenation

```bash
python least_to_most.py --task last_letter --n-words 4 8 12 --num-samples 20 --output results.jsonl
python least_to_most.py --backend openai --task last_letter --n-words 4 8 12 --num-samples 50 --workers 16 --output results.jsonl
```

Both methods run on the same generated lists (`--seed`). The summary has one line per list length with both accuracies and their difference. One JSON line per item and method is written to the output file as the run progresses.

5) GSM8K (downloads the dataset)

```bash
python least_to_most.py --task gsm8k --num-samples 30 --output results_gsm8k.jsonl
```

Options: `--model` (default `Qwen/Qwen2.5-1.5B-Instruct` for hf, `gpt-4o-mini` for openai), `--method least_to_most|cot|both`, `--dtype float32|bfloat16|float16` (hf only; default float32 on CPU, float16 on GPU), `--workers N` (openai only; items sent in parallel, rows still written in order), `--seed`.

## Files

- `least_to_most.py`: prompts, decomposition, sequential solving, CoT baseline, grading and the CLI
- `tests/test_least_to_most.py`: offline tests with scripted stand-ins for the model
- `requirements.txt`: runtime dependencies for the local backend (the OpenAI backend needs `openai`, plus `datasets` for GSM8K, instead of torch/transformers)
- `results/last_letter_gpt-4o-mini.jsonl`, `results/gsm8k_gpt-4o-mini.jsonl`: per-example rows of the runs reported above

## Offline checks

```bash
python -m pip install pytest
python -m pytest tests -q
```

These tests do not import torch, download anything or make API calls. They cover the prefix decomposition, that each subproblem prompt contains the earlier solved ones, parse-miss handling, stop-string cutting, the GSM8K decomposition fallback, per-row output, and a guard against a known GSM8K test question appearing in the few-shot prompts.
