# Reflexion (minimal)

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of Reflexion_Paper](media/terminal-demo.gif)

Screen recording of the existing implementation using OpenAI `gpt-4o-mini`, at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


Paper: [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366)

## Algorithmic flow (paper)

1) The actor attempts the task and produces an answer.
2) An evaluator judges the attempt and returns feedback.
3) A reflector summarizes lessons from the attempt and feedback.
4) The actor retries with a memory of recent reflections.
5) Repeat until the task passes or the trial limit is reached.
6) The actor receives the most recent `omega` reflections at each iteration.

In this implementation `omega = 0` disables the memory (plain retries, no reflection calls), and no reflection is generated after the last trial because nothing would read it.

## Exceptions in this repo

- CoT-based Reflexion only; the ReAct/tool-calling variant is not implemented yet.
- The evaluator is an LLM judge instead of environment reward or task-specific tests as in the paper. In the demo the judge is the same model as the actor (`gpt-4o-mini`), so a PASS is the model's own assessment, not a verified check: it can pass an answer that violates a constraint or fail one that satisfies it.
- No benchmark is run here (the paper reports HotPotQA, ALFWorld and HumanEval); the demo is a single task.
- The actor replies in two plain-text sections (`TRAJECTORY:` / `ANSWER:`) so the answer is always the text the task asked for. If the reply does not follow the format, the raw text is used as the answer. Invalid evaluator responses fail closed.
- Reflection memory is single-task only; the paper also explores cross-task memory which I personally thought was not really needed at a simpler level.

## Run the code

1) Install deps

```bash
pip install -r requirements.txt
```

2) Set your API key

Set the environment variable before running (PowerShell):

```powershell
$env:OPENAI_API_KEY="sk-..."
```

3) Run the demo

```bash
python core.py
```

For each trial this prints how many reflections were in the actor prompt, a one-line summary of the answer, the evaluator's verdict with its feedback, and the reflection written after a failed trial. It ends with `Result: PASSED after N trial(s)` (exit code 0) or `NOT PASSED` (exit code 2).

Options: `--task "..."` (your own task), `--max-trials 5`, `--omega 3`, `--model gpt-4o-mini`, `--show-answer` (print the final answer in full).

## Files

- `core.py`: actor, evaluator and self-reflection roles, the Reflexion loop, and the demo CLI
- `test_judge.py`: offline tests for the evaluator's fail-closed parsing
- `test_reflexion.py`: offline tests for the loop (memory, `omega` window, early exit), the actor format, JSON parsing and the CLI trace
- `requirements.txt`: runtime dependency

## Offline checks

```bash
python -m pip install pytest
python -m pytest test_judge.py test_reflexion.py -q
```

These tests use scripted responses and a fake client. They make no API calls and do not need the `openai` package.
