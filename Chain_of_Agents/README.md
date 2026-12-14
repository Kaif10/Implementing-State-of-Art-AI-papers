# Chain-of-Agents (CoA)

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of Chain_of_Agents](media/terminal-demo.gif)

Screen recording of the existing implementation using OpenAI `gpt-4o-mini`, at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


Paper: [Chain of Agents: Large Language Models Collaborating on Long-Context Tasks](https://arxiv.org/abs/2406.02818)

A single LLM reading a very long input tends to lose facts buried in the middle (the needle-in-a-haystack problem). Chain-of-Agents avoids this by never showing any one agent the whole input: worker agents read it chunk by chunk and pass a running summary down the chain, and a manager agent answers from the last summary.

## Algorithmic flow (paper)

1) Split the long input into sentences  and greedily chunk them under a token budget `k`  (Algorithm 2) 
2) Run a chain of worker agents over chunks to produce Communication Units (CUs) in sequence (Algorithm 1).
3) Pass the final CU to a manager agent to synthesize the final answer.
4) Optionally run multi-path variants (bidir, perm5, self5) to explore different orderings or sampling.
5) Select the final output by majority vote or a judge model.


Let the corpus be split into `n` chunks:

`chunks = [c1, c2, ..., cn]`
### Flow 
Agent run left-to-right:

- Agent 1 reads: `c1` → writes `CU1`
- Agent 2 reads: `CU1 + c2` → writes `CU2`
- Agent 3 reads: `CU2 + c3` → writes `CU3` (each agent's input is the previous agent's summary plus its own chunk)
- ...
- Agent n reads: `CU(n-1) + cn` → writes `CUn`

Then the manager agent reads:

`CUn (+ task requirements + query)` → final output

So the CU is the **compressed memory** of everything important seen so far — each worker agent updates it using its own chunk.

---


## Exceptions in this repo
- No paper datasets or evaluation harness are included.
- Part of `k` (1024 tokens by default) is reserved for the previous CU when chunking, and the previous CU is trimmed to that size, so later worker prompts cannot overflow `k`.
- `bidir` supports only the judge selector: with two paths a majority vote would always return the first path's answer, so `--multipath bidir --selector vote` is rejected.
- `perm5` never runs the same chunk order twice, so an input with `l` chunks runs `min(5, l!)` paths.
- Votes compare answers ignoring case, spacing, and surrounding punctuation; a tie goes to the earliest path.
- The paper does not publish a judge prompt; `coa/prompts.py` uses a minimal one.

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

3) Run a single-path chain

```bash
python run.py --input_file doc_test.txt --task_requirements_file req_qa.txt --query "What clearance tier does the agent codenamed Cinder hold?" --k 1350 --debug
```

`doc_test.txt` is only 347 tokens, so the default `--k 8192` would put it in a single chunk and no chain would run. `--k 1350` (of which 1024 tokens are reserved for the previous CU) splits it into two chunks: the alias "Cinder is Jonas Pike" is in chunk 1, and his badge and clearance tier are in chunk 2. Worker 2 can only answer because worker 1 passed the alias along in CU1. `--debug` prints the chunk count and every worker's CU before the manager's answer; without it only the answer is printed.

4) Run a multi-path variant (optional)

```bash
python run.py --input_file doc_test.txt --task_requirements_file req_qa.txt --query "What clearance tier does the agent codenamed Cinder hold?" --k 1250 --multipath perm5 --selector vote --debug
python run.py --input_file doc_test.txt --task_requirements_file req_qa.txt --query "What clearance tier does the agent codenamed Cinder hold?" --k 1350 --multipath bidir --selector judge --debug
```

The first command uses `--k 1250` to get three chunks, so `perm5` has five distinct chunk orders to vote over.

## Demo command

```bash
python run.py --input_file doc_test.txt --task_requirements_file req_qa.txt --query "What clearance tier does the agent codenamed Cinder hold?" --k 1350 --debug
```

The correct answer is Tier 4 (printed as `4`, `Tier 4`, or `Clearance Tier 4`). With `gpt-4o-mini` roughly one run in five ends in `not mentioned`: worker 2 has to link Cinder to Jonas Pike to badge JP-44 to Tier 4, and sometimes drops the link. The `perm5` vote in step 4 is the paper's remedy for a single unreliable path.

## Files

- `coa/chunking.py`: Algorithm 2
- `coa/coa.py`: Algorithm 1 and multipath orchestration
- `coa/prompts.py`: worker/manager prompts from paper tables
- `coa/llm.py`: OpenAI Responses API wrapper and token counting
- `run.py`: CLI entry point

## Offline checks

From this folder, run `python -m pytest tests -q` after installing its requirements and `pytest`. These checks use scripted responses and make no API calls.

`k` is the input-text token budget. Reserve room separately for output tokens and provider message overhead when selecting a model context limit. Oversized sentences are split without breaking Unicode characters, and assembled worker/manager prompts are checked before generation.
