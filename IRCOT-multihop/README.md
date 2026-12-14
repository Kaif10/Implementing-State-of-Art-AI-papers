# IRCOT (Iterative Retrieval Chain-of-Thought) Implementation

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of IRCOT-multihop](media/terminal-demo.gif)

Screen recording of the existing implementation using OpenAI `gpt-4o-mini`, at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


Demo command (run from this folder, takes about 30 seconds):

```bash
python main.py answer --data_dir data --demos demos/demos_M2_seed0.json --question "In which city did the first winner of the Nobel Prize in Physics die?" --K 2 --trace
```

Implementation of IRCoT, [Interleaving Retrieval with Chain-of-Thought Reasoning for
Knowledge-Intensive Multi-Step Questions](https://arxiv.org/abs/2212.10509).

## How IRCoT works

A multi-hop question often cannot be answered from what the question alone retrieves:
the second document only becomes findable once the first fact is known. IRCoT
alternates two steps until the reasoning reaches an answer:

1. **Retrieve** `K` paragraphs for the question and add them to the collected set.
2. **Reason**: with the collected paragraphs and the chain of thought so far, generate
   the next CoT sentence (only the first generated sentence is kept).
3. **Retrieve** `K` more paragraphs using that sentence as the query, and repeat from 2.
4. **Stop** when a sentence contains "answer is", repeats an earlier one, or after
   `max_steps` (8) sentences. At most 15 paragraphs are collected.
5. **Read**: a separate CoT pass over all collected paragraphs produces the final answer.

In the demo above the question retrieves the Nobel Prize article but not the article
about the laureate. The first CoT sentence names him, and that sentence retrieves the
article that holds the answer.

## Setup

```bash
pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your environment (`export OPENAI_API_KEY=...`, or
`$env:OPENAI_API_KEY="..."` in PowerShell). All commands below run from this folder.

## Usage

Answer one question and print the retrieval and reasoning steps:

```bash
python main.py answer --data_dir data --demos demos/demos_M2_seed0.json --question "Where is the scientist whose theory of mechanics was superseded by relativity buried?" --K 2 --trace
```

With `--trace`, each `[retrieve]` line lists the retrieved titles and which of them
are new, each `[reason N]` line is one CoT sentence, `[stop]` gives the termination
reason, and `[reader]` is the reader's output. Without `--trace` only the answer is
printed. `--model` defaults to `gpt-4o-mini` (or `OPENAI_MODEL`), `--K` to 4.

Rebuild the few-shot demo sets (already committed under `demos/`):

```bash
python main.py build-demos --source demos_source.jsonl --out_dir demos
```

This writes `demos_M{M}_seed{seed}.json` for `--Ms 1 2 3` and `--seeds 0 1 2`. Each
set samples `--n_demos` (default 3) examples and gives every example its gold
paragraphs plus `M` distractors, shuffled. Asking for more demos than the source
file holds prints a warning and uses all of them.

Sweep `K` and `M` on the development set, averaging over the three demo sets:

```bash
python main.py tune --data_dir data --dev dev.jsonl --demos_dir demos --Ks 2 4 --Ms 2 --out results_gpt-4o-mini.jsonl
```

`tune` prints exact match and token-level F1 per configuration. `--Ks`, `--Ms` and
`--seeds` default to the full grid (`2 4 6 8`, `1 2 3`, `0 1 2`); `--max_examples`
limits the number of development questions; `--out` saves every prediction.

## Data

- `data/`: nine short Wikipedia-style articles (Einstein, relativity, quantum
  mechanics, the Nobel Prize, Alfred Nobel, Wilhelm Rontgen, Isaac Newton, Ulm,
  Munich). Each file is one BM25 paragraph; any folder of text files works.
- `dev.jsonl`: seven two-hop questions over that corpus, as
  `{"question", "answer", "supporting_documents"}`.
- `demos_source.jsonl`: five annotated two-hop examples on unrelated topics (music,
  geography, art, film), as `{"question", "cot", "gold_docs", "distractor_docs"}`.
  Each CoT is one sentence per hop followed by `So the answer is: ...`.

The demonstrations are deliberately disjoint from the retrieval corpus. `tune`
refuses to run if a development question also appears in a demo, if a development
answer appears in any demo paragraph or CoT, or if a demo paragraph comes from a
development supporting document. The offline tests assert the same for every
committed demo set, and that no demo paragraph is copied from `data/`.

## Measured result

One run of the `tune` command above with `gpt-4o-mini`, on the seven bundled
development questions, three demo sets per configuration:

| K | M | Demo sets | Questions | EM (per demo set) | Mean EM | Mean F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 3 | 7 | 0.857, 1.000, 0.857 | 0.905 | 0.905 |
| 4 | 2 | 3 | 7 | 1.000, 1.000, 1.000 | 1.000 | 1.000 |

Per-question predictions are in `results_gpt-4o-mini.jsonl`. This is a smoke
evaluation on a nine-paragraph corpus, not a benchmark, and the model has very
likely seen these facts in training; the numbers show that the pipeline runs end to
end, not how well IRCoT works.

## Differences from the paper and limitations

- The reader is the CoT reader with the same demonstrations as the reasoning step.
  The paper also evaluates a direct (no CoT) reader; that variant is not implemented.
- The demonstrations are five hand-written examples, not the paper's annotated
  HotpotQA, 2WikiMultihopQA, MuSiQue and IIRC examples, and no paper dataset is bundled.
- Retrieval is BM25 over a local folder through LlamaIndex rather than Elasticsearch.
  The paper titles are replaced by file names in the prompt.
- Scoring is normalized exact match and token-level F1 on the answer. Evidence
  recall and reasoning quality are not measured.
- Context is assembled under a character budget (12,000), not a token budget.
- The first sentence is cut with a punctuation rule that guards common abbreviations
  and initials. It is a heuristic, not a sentence tokenizer.
- The leakage checks are exact string checks after normalization. They do not catch
  paraphrased or semantic overlap, so review new data by hand as well.
- `ircot_answer` lowers `similarity_top_k` on the retriever it is given, so
  concurrent callers should use separate retriever instances.

## Tests

```bash
python -m pytest tests -q
```

The tests stub the model and the retriever, so they need `openai` and `pytest` but
no API key, network access or retrieval dependencies.
