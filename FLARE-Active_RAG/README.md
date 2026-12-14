# FLARE: Forward-Looking Active REtrieval-Augmented Generation

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of FLARE-Active_RAG](media/terminal-demo.gif)

Screen recording of the existing implementation using OpenAI `gpt-4o-mini`, at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


Demo command (run from this folder, takes about 20 seconds):

```bash
python main.py answer --data_dir data --question "When did the Renaissance period occur and who were its key figures?" --theta 0.8 --trace
```

API-based implementation of the FLARE retrieval loop (https://arxiv.org/abs/2305.06983).

## How FLARE works

1. **Draft the next sentence** without committing to it (the forward look).
2. **Check token confidence.** If the lowest token probability in the draft is below `theta`, retrieve.
3. **Build the query** from the draft with its low-confidence tokens (probability below `beta`) masked out.
4. **Regenerate the sentence** with the retrieved documents in context.
5. **Append the sentence** and repeat until the model has nothing more to add.

The point of the method: retrieval happens only when the model is unsure, and the
query describes what the model is about to say rather than what it has already said.

## Setup

```bash
pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your environment (`export OPENAI_API_KEY=...`, or
`$env:OPENAI_API_KEY="..."` in PowerShell). All commands below run from this folder.

## Usage

Answer one question and print each step:

```bash
python main.py answer --data_dir data --question "What is quantum computing?" --trace
```

With `--trace`, every step prints the draft sentence, its minimum token probability
against `theta`, the decision (`RETRIEVE` or `SKIP`), and for a retrieval the masked
query, the retrieved file names and the rewritten sentence. Without `--trace` only
the answer is printed.

Score the bundled question set:

```bash
python main.py test --out results_gpt-4o-mini.jsonl
```

`test` answers every question in `test_questions.jsonl`, prints token-level F1
against the reference answer, and reports how many generated sentences triggered
retrieval. `--out` saves the per-question rows.

### Options (both commands)

| Flag | Default | Meaning |
| --- | --- | --- |
| `--model` | `gpt-4o-mini` (or `OPENAI_MODEL`) | Chat model; must return token logprobs |
| `--top_k` | 3 | Documents retrieved per query |
| `--theta` | 0.4 | Retrieve when the lowest token probability is below this (paper: 0.4 or 0.8) |
| `--beta` | 0.4 | Mask draft tokens below this probability out of the query (paper: 0.4) |
| `--max_steps` | 10 | Upper bound on generated sentences |

`answer` also takes `--data_dir` (required), `--question` (required) and `--trace`.
`test` also takes `--data_dir` (default `data`), `--questions` (default
`test_questions.jsonl`) and `--out`.

## Measured result

One run of `python main.py test --out results_gpt-4o-mini.jsonl` with `gpt-4o-mini`
and the defaults above, on the four bundled questions:

| Questions | Mean token F1 | Sentences generated | Sentences that triggered retrieval |
| --- | --- | --- | --- |
| 4 | 0.531 | 7 | 2 |

Per-question rows are in `results_gpt-4o-mini.jsonl`. This is a smoke check on a
four-document corpus, not a benchmark: F1 is computed against one free-text
reference per question, and the run is not deterministic.

## Data

Put `.txt` or `.md` files in a folder and pass it as `--data_dir`. The bundled `data/`
folder holds four short articles (quantum computing, artificial intelligence, the
Renaissance, blockchain). Questions are JSONL rows of `{"question": ..., "answer": ...}`.

## Implementation notes and limitations

- Only masking-based query formulation (the paper's implicit query) is implemented.
  The paper's other variants, question generation for the low-confidence span and
  FLARE-instruct (the model emits search queries itself), are not.
- Retrieval is local BM25 (LlamaIndex) over the files in `--data_dir`; the question is
  used for one initial retrieval before the first sentence.
- Confidence uses only the tokens of the first drafted sentence. Token bytes keep the
  alignment correct across multi-byte characters. If logprobs are missing or do not
  align, the step retrieves; if masking removes every word, the question is the query.
- Generation stops when the model stops after the sentence it just wrote, replies
  with the `[DONE]` marker, returns nothing, repeats an earlier sentence, or reaches
  `--max_steps`. The paper works with a completion model that simply continues the
  text; a chat model restarts the answer when handed a prefix, so after the first
  sentence the prompt asks for the missing part or the marker.
- Sentences are split on `.`, `!` and `?` with a small guard for common abbreviations,
  initials and list numbering. It is a heuristic, not a full sentence tokenizer.
- A draft is limited to 50 tokens and retried once with 100. A sentence still
  unfinished after that is kept as a fragment instead of failing the run.
- A retrieved document that does not fit the context budget is truncated, not dropped.

## Tests

```bash
python -m pytest tests -q
```

The tests stub the model and the retriever, so they need `openai` and `pytest` but
no API key, network access or retrieval dependencies.
