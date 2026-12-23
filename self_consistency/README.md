# Self-Consistency Decoding

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of self_consistency](media/terminal-demo.gif)

Screen recording of this implementation (OpenAI / gpt-4o-mini), at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


Paper: [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171)

Instead of trusting one greedy chain-of-thought path, sample several reasoning paths for the same prompt and return the answer most of them agree on. This folder implements the method with a local Hugging Face model or the OpenAI API and compares it with greedy chain of thought on the same questions.

## Algorithmic flow (paper)

1) Build a few-shot chain-of-thought prompt for the task.
2) Sample multiple reasoning paths with stochastic decoding.
3) Extract the final answer from each sampled path.
4) Take the majority vote over answers to select the final prediction.

## Exceptions in this repo

- The paper evaluates UL2, GPT-3, LaMDA and PaLM. This repo uses a small local Qwen2.5 Instruct model (`Qwen/Qwen2.5-1.5B-Instruct` in the CLI, the 3B model in the notebook) or an OpenAI chat model (`--backend openai`, default `gpt-4o-mini`).
- Default is 10 sampled paths (`--num-samples`); the paper uses 40. Sampling uses temperature 0.7 and top-k 40, one of the settings in the paper. The OpenAI API has no top-k, so that backend samples with temperature only; its m paths come from one request (`n=m`).
- Two short hand-written exemplars per task instead of the paper's eight.
- Only the plain majority vote is implemented, not the probability-weighted variants the paper also reports.
- Paths whose answer cannot be parsed abstain from the vote; ties go to the answer that appeared first.
- Numeric answers are normalized before voting (`1000`, `1,000.0`, `$1e3` are one answer). Short-text answers are lower-cased and stripped of quotes, punctuation and a leading article.

## Results

<!-- RESULTS -->
GSM8K test, first 100 questions, `gpt-4o-mini`, same questions and prompt for both methods. Self-consistency: m=10 sampled paths, temperature 0.7, seed 0. Greedy: temperature 0. Run on 2026-11-14.

| Method | Correct | Accuracy (95% Wilson interval) |
| --- | --- | --- |
| Greedy chain of thought (1 path) | 91/100 | 91.0% [84, 95] |
| Self-consistency (m=10, majority vote) | 94/100 | 94.0% [88, 97] |

Self-consistency fixed 3 questions that the greedy path got wrong and broke none. That is a difference of +3.0 points with a paired-bootstrap 95% interval of 0 to +7, and an exact McNemar p of 0.25: the direction matches the paper, but this run is too small to separate it from chance. The model is close to saturating GSM8K, so there is little room for a gain. `python scripts/intervals.py` (run from the repository root) recomputes these figures from the per-example file. 999 of the 1000 sampled paths and all 100 greedy paths had a parsable answer.

```bash
python self_consistency.py --backend openai --eval gsm8k --limit 100 --num-samples 10 --seed 0 --max-new-tokens 1024 --workers 8 --output results/gsm8k_greedy_vs_sc_gpt-4o-mini.jsonl
```

`--max-new-tokens 1024` matters here: `gpt-4o-mini` writes long solutions, and a first run with a 256-token cap cut off 24 of the 100 greedy paths before their answer line (73% greedy vs 90% self-consistency). That gap was a truncation artifact, so the run was discarded and is not reported.

Per-example rows: `results/gsm8k_greedy_vs_sc_gpt-4o-mini.jsonl`. No local-model (Qwen) run is reported.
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

3) One question

```bash
python self_consistency.py --num-samples 10 --seed 0
python self_consistency.py --backend openai --num-samples 10 --seed 0
```

Prints the greedy chain-of-thought answer, the parsed answer and reasoning of every sampled path, the vote histogram and the final answer. Use `--question "..."` for another question and `--task commonsense` for short-text answers.

4) Greedy CoT vs self-consistency on GSM8K

```bash
python self_consistency.py --eval gsm8k --limit 30 --num-samples 10 --seed 0 --output results.jsonl
python self_consistency.py --backend openai --eval gsm8k --limit 100 --num-samples 10 --seed 0 --max-new-tokens 1024 --workers 8 --output results.jsonl
```

Both methods answer the same first `--limit` test questions with the same model and prompt. One JSON line per question (gold, both predictions, vote counts, raw outputs) is written to the output file as the run progresses. Cost grows with `limit * (num-samples + 1)` generations.

Options: `--model` (default `Qwen/Qwen2.5-1.5B-Instruct` for hf, `gpt-4o-mini` for openai), `--temperature`, `--top-k` (hf only), `--max-new-tokens` (default 512), `--dtype float32|float16|bfloat16` (hf only; default float32 on CPU, float16 on GPU), `--workers N` (openai only; questions sent in parallel, rows still written in order).

5) Notebook (optional, GPU/Colab)

`self_consistency_decoding.ipynb` runs the same functions interactively. Run it from this folder, or upload `answer_parsing.py` and `self_consistency.py` next to it in Colab. `MODEL_ID` and `M` are set in the first code cell. It is saved without outputs.

## Files

- `answer_parsing.py`: answer extraction, normalization, trimming and majority vote (no model dependencies)
- `self_consistency.py`: prompt, model wrappers (local and OpenAI), greedy baseline, self-consistency pipeline, CLI and GSM8K eval
- `self_consistency_decoding.ipynb`: notebook front end for the two modules
- `tests/test_answer_parsing.py`: offline tests for parsing and voting
- `tests/test_self_consistency.py`: offline tests for the pipeline, CLI output and eval with a scripted generator
- `requirements.txt`: runtime dependencies for the local backend (the OpenAI backend needs `openai` and `datasets` instead of torch/transformers)
- `results/gsm8k_greedy_vs_sc_gpt-4o-mini.jsonl`: per-example rows of the run reported above

## Offline checks

```bash
python -m pip install pytest
python -m pytest tests -q
```

These tests use a scripted generator and a fake OpenAI client in place of the model. They do not import torch, download anything or make API calls.
