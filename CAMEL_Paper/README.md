# CAMEL (Role-Playing Agents)

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of CAMEL_Paper](media/terminal-demo.gif)

Screen recording of the existing implementation using OpenAI `gpt-4o-mini`, at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


Paper: [CAMEL: Communicative Agents for "Mind" Exploration of Large Language Model Society](https://arxiv.org/abs/2303.17760)

In this paper, the authors  study the assistant-user scenario, where a preliminary idea is given at the start. Agents will conceptualize the idea into a specific task and complete it autonomously through conversations.

The core methodology of the paper is pretty simple, build communicative agents like USER and assistant agent pair, where you just give them a task prompt and they (the USER and assistant agents) are prompted in a way to go back and forth to complete the task with some stopping conditions implemented

## Algorithmic flow (paper)

1) Use a task specifier to refine a preliminary task into a clear instruction with roles and constraints.
2) Initialize the User and Assistant role prompts for the selected mode (AI Society or Code, the 2 modes they experiment on in the paper).
3) Alternate turns between User and Assistant, conditioning each response on the role prompt and conversation history.
4) Stop when a termination rule fires: max messages, user no-instruct rounds, `<CAMEL_TASK_DONE>`, or role reversal.


## Run the code

1) Install deps

```bash
python -m venv .venv
. .venv/bin/activate  # PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2) Set your API key

```powershell
$env:OPENAI_API_KEY="sk-..."
```

3) Run AI Society mode

```bash
python run.py --mode ai_society --task "Draft a basic trading strategy" --assistant-role "Python Programmer" --user-role "Stock Trader"
```

4) Run Code mode

```bash
python run.py --mode code --task "Build a simple backtest function" --domain Finance --language Python
```

Every run ends with a `=== TERMINATED: <reason> ... ===` line naming the rule that stopped the conversation: `task_done`, `max_messages`, `user_no_instruct`, or `role_reversal`. Use `--model` to pick another chat model (default `gpt-4o-mini`).

## Demo command

```bash
python run.py --mode code --task "Write a Python function add(a, b) and demonstrate add(2, 3)." --max-messages 6
```

Prints the specified task, each User instruction and Assistant solution, and the termination reason. With `gpt-4o-mini` the user agent usually keeps refining the task, so this run ends with `max_messages after 3 turn(s)`; it ends with `task_done` when the user agent sends `<CAMEL_TASK_DONE>` first.

## Exceptions in this repo

- The paper also stops a conversation when the model's token limit is reached. This repo has no token-limit rule; `--max-messages` bounds the conversation instead.
- The user's instruction format is parsed leniently (markdown bold, list prefixes, a missing `Input:` line) so formatting noise does not count as a no-instruct round.

## Files

- `prompts.py`: prompt templates from the paper (AI Society and Code)
- `agents.py`: chat model wrapper and role-playing agent state
- `session.py`: task specification, parsing, and termination logic
- `run.py`: CLI entry point


## Offline checks

From this folder, run `python -m pytest tests -q` after installing its requirements and `pytest`. These checks use scripted responses and make no API calls.
