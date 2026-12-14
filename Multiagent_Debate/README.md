# Multi-Agent Debate (MAD)

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of Multiagent_Debate](media/terminal-demo.gif)

Screen recording of the existing implementation using OpenAI `gpt-4o-mini`, at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


Paper: [Improving Factuality and Reasoning in Language Models through Multiagent Debate](https://arxiv.org/abs/2305.14325)


This folder implements the Multi-Agent Debate setup: multiple independent agents answer the same task, then refine their answers over debate rounds by reading each others' responses. For comparable tasks, the final answer is selected by majority vote over parsed outputs.

## Algorithmic flow (paper)

1) Initialize N agents, each with its own conversation history.
2) Round 1: each agent answers the task prompt (task-specific start prompt).
3) Rounds 2..R: for each agent, provide the other agents' last-round responses (concat or summarized) and ask to update its original answer based on the other answers it saw from the other agents.
4) Select the final output by majority vote over the agents' parsed final-round answers.

## Exceptions in this repo

- Uses OpenAI chat models and a minimal prompt set from the paper tables.
- Only the paper's core tasks are included: arithmetic, GSM8K, MMLU, biography, and chess.
- Every agent gets a system prompt that is not in the paper: "You are one of multiple independent agents solving the same problem. Think independently and do not simply mirror other agents."
- Early stop is a repo addition: for arithmetic, GSM8K, and MMLU the debate ends as soon as all agents' parsed answers agree (never before round 2). The paper always runs the configured number of rounds.
- The arithmetic prompts add one sentence to the paper's wording, asking for a last line `Final answer: <number>`, so that a reply ending "I agree with Agent 2." is not parsed as the answer 2.
- A tied vote goes to the tied answer given by the lowest-numbered agent, and the CLI prints that there was no majority.
- Chess and biography outputs are not voted on; the final output is Agent 1's last-round response, and the biography eval scores that response only.
- Optional summarization of other-agent responses is a simple LLM summary prompt.

## Run the code

1) Install deps

```bash
python -m venv .venv
# PowerShell: .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

2) Set your API key

```powershell
$env:OPENAI_API_KEY="sk-..."
```

3) Run a debate

```bash
python run_mad.py --task gsm8k --query "If John has 12 apples and gives away 5, how many remain?"
```

4) Run with summarization of other agents (optional)

```bash
python run_mad.py --task mmlu --query "What is the capital of Canada? (A) Toronto (B) Ottawa (C) Vancouver (D) Montreal" --other_mode summarize
```

5) Biography eval with LLM critic (optional)

```bash
python run_mad.py --task biography --query "Alan Turing" --bio_facts_file facts_alan_turing.txt --bio_person "Alan Turing"
```

`facts_alan_turing.txt` is a small sample of ground-truth facts, one per line. The critic labels each fact yes, no, or uncertain against the biography; the yes rate is reported over decided facts and shown as `n/a` when none were decided.

## Demo command

```bash
python run_mad.py --task gsm8k --query "Alice has 4 brothers and she also has 1 sister. How many sisters does Alice's brother have?" --agents 3 --rounds 2 --temperature 0.7 --print_agents
```

`--print_agents` prints the last-round responses and a `PARSED ANSWERS PER ROUND` table before the final answer. On this problem `gpt-4o-mini` agents typically split between 1 and 2 in round 1 and the majority settles on the correct answer, 2, after reading each other's reasoning.

## Files

- `mad_core.py`: prompts, parsing, debate loop, and majority vote
- `run_mad.py`: CLI entry point
- `mad_bio_eval.py`: optional biography evaluation (Appendix A.2-style)


## Offline checks

From this folder, run `python -m pytest tests -q` after installing its requirements and `pytest`. These checks use scripted responses and make no API calls.

For sampling diversity, set `--temperature 0.7`. The default `0.0` is useful for debugging; separate calls with the same prompt can produce the same answer. Compare debate with independent sampling under the same total token budget when evaluating accuracy.
