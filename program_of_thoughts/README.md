# Program of Thoughts (PoT)

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of program_of_thoughts](media/terminal-demo.gif)

Screen recording of this implementation (OpenAI / gpt-4o-mini), at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


Paper: [Program of Thoughts Prompting: Disentangling Computation from Reasoning for Numerical Reasoning Tasks](https://arxiv.org/abs/2211.12588)

Chain of Thought asks the model to reason and to do the arithmetic in text. Program of Thoughts keeps the reasoning with the model but moves the computation out: the model writes a Python program and a real interpreter runs it. This folder implements that pipeline end to end and grades it against a Chain of Thought baseline on the same questions, with either a small local model or the OpenAI API.

## Algorithmic flow (paper)

1) Build a few-shot prompt whose exemplars answer each question with a Python program.
2) The model writes a program for the new question, storing the result in `answer`.
3) Execute the program in a Python interpreter.
4) Read the value of `answer` and compare it with the gold answer.
5) Baseline: prompt the same model with Chain of Thought on the same questions and compare accuracy.

## Exceptions in this repo

- Runs a local Hugging Face model (`Qwen/Qwen2.5-1.5B-Instruct`, the default backend) or an OpenAI chat model (`--backend openai`, default `gpt-4o-mini`) instead of Codex / GPT-3.
- Three exemplars instead of the paper's eight for GSM8K. The questions are three of the eight CoT exemplars from Wei et al. (2022); the programs were written by hand. CoT and PoT use the same three questions.
- Greedy decoding only; the paper's self-consistency variant is not implemented.
- GSM8K only, on the first `--num-samples` test questions.
- If the program does not define `answer`, the harness reads the last top-level assigned variable, and after that the last number the program printed. Small models often store the result under a descriptive name such as `total_cost`.
- Answers are compared numerically with an absolute tolerance of 1e-6, because programs compute in binary floating point (`100 * 1.1` is `110.00000000000001`). The comparison is exact rational arithmetic, so large integers that differ by 1 are still different.

## Results

<!-- RESULTS -->
`gpt-4o-mini`, greedy (temperature 0), first 200 test questions, the same questions for both methods. Run on 2026-11-14.

| Dataset | Chain of Thought | Program of Thoughts | PoT - CoT | Only CoT right / only PoT right | McNemar p |
| --- | --- | --- | --- | --- | --- |
| GSM-Hard (one number per question made large) | 110/200 = 55.0% [48, 62] | 169/200 = 84.5% [79, 89] | +29.5 points [+23.0, +36.0] | 2 / 61 | < 0.001 |
| GSM8K | 188/200 = 94.0% [90, 97] | 184/200 = 92.0% [87, 95] | -2.0 points [-5.5, +1.5] | 8 / 4 | 0.39 |

Brackets are 95% intervals: Wilson intervals on each accuracy, and a paired bootstrap over questions on each difference. `python scripts/intervals.py` (run from the repository root) recomputes all of them from the per-example files.

GSM-Hard, from the PAL paper, is GSM8K with one number in each question replaced by a large one (for example 4 becomes 4933828), so the reasoning is unchanged and only the arithmetic gets harder. That isolates the claim of the PoT paper: the model does the reasoning, the interpreter does the computation. Chain of thought loses 39 points when the numbers get large; PoT loses 7.5.

On GSM-Hard the gain is far outside the noise: PoT alone was right on 61 questions and chain of thought alone on 2. On plain GSM8K the two are within 4 questions of each other and the interval on the difference includes zero, so this run shows no difference there, because `gpt-4o-mini` rarely makes arithmetic slips on small numbers, so there is little for the interpreter to fix. Every PoT program on GSM-Hard ran (`200 ok`); on GSM8K one raised an error.

```bash
python program_of_thought.py --backend openai --dataset gsm-hard --method both --num-samples 200 --workers 8 --output results/gsm_hard_cot_vs_pot_gpt-4o-mini.jsonl
python program_of_thought.py --backend openai --dataset gsm8k --method both --num-samples 200 --workers 8 --output results/gsm8k_cot_vs_pot_gpt-4o-mini.jsonl
```

Per-example rows are in `results/`. No local-model (Qwen) run is reported.
<!-- /RESULTS -->

## Run the code

1) Install deps (Python 3.12)

```bash
python -m venv .venv
# PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

2) Choose a backend

- Local model (default): nothing to set. The first run downloads the ~3 GB Qwen model.
- OpenAI API: add `--backend openai` to any command below and set the key first. torch is not needed on this path (`pip install openai` is enough).

```powershell
$env:OPENAI_API_KEY="sk-..."
```

3) One question as a demo

```bash
python program_of_thought.py --demo
python program_of_thought.py --backend openai --demo
```

Prints the question, the CoT answer, the generated program, the executed result and whether each is correct. Add `--method pot` to skip the CoT call.

4) CoT vs PoT on GSM8K

```bash
python program_of_thought.py --method both --num-samples 50 --output results.jsonl
python program_of_thought.py --backend openai --method both --num-samples 200 --workers 8 --output results.jsonl
```

Both methods are graded on the same questions with the same model. The summary reports each accuracy, the difference in points, and a status breakdown (`ok`, `no_code`, `error`, `timeout`, `no_answer_var` for PoT; `ok`, `no_answer` for CoT). One JSON line per question and method (raw output, extracted code, predicted and gold answer, status) is written to the output file as the run progresses, so an interrupted run keeps its rows.

Options: `--model` (default `Qwen/Qwen2.5-1.5B-Instruct` for hf, `gpt-4o-mini` for openai), `--dtype float32|float16|bfloat16` (hf only; default float32 on CPU, float16 on GPU), `--workers N` (openai only; questions sent in parallel, rows still written in order), `--temperature`, `--max-new-tokens`, `--exec-timeout`.

## Security note

This script executes code written by a language model. The child process is restricted in these ways:

- a wall-clock timeout (`--exec-timeout`), after which it is killed;
- `python -I`: `PYTHON*` environment variables and the user site directory are ignored, and the working directory is not on the import path. Installed packages stay importable, because the paper's programs use SymPy;
- an environment with no API keys, tokens or `PATH`;
- an empty temporary working directory, deleted afterwards;
- no stdin, and it is killed if it prints more than 64 kB.

This limits accidents. It is not a sandbox: the program runs as your user and can still read and write any file you can, open network connections, and start other processes (which the timeout does not kill). For untrusted prompts or large-scale runs, run the whole script inside a container or VM without network access.

## Files

- `program_of_thought.py`: prompts, code extraction, program execution, grading, CoT baseline and the evaluation CLI
- `tests/test_scoring.py`: offline tests for code extraction, execution and numeric grading
- `tests/test_pipeline.py`: offline tests for the full pipeline with a fake model
- `requirements.txt`: runtime dependencies for the local backend (the OpenAI backend needs only `openai`)
- `results/`: per-example rows of the two runs reported above

## Offline checks

```bash
python -m pip install pytest
python -m pytest tests -q
```

These tests use a scripted fake model and a fake OpenAI client, and make no API calls. They do not import torch or download anything; they do start short-lived Python subprocesses to run fixture programs.
