# Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection

<!-- native-api-terminal-demo -->
## Terminal demo

![Actual terminal screen recording of self_rag](media/terminal-demo.gif)

Screen recording of the existing implementation using OpenAI `gpt-4o-mini` and `text-embedding-3-large` for indexing, at normal playback speed. The animation plays inline. Commands, source revision, and terminal output are saved in `media/`.


Demo commands (run from this folder; indexing takes a few seconds, answering about 15):

```bash
python main.py ingest --docs kb --out faiss_index
python main.py ask --index faiss_index --trace "Which company services require MFA?"
```

An implementation of the [Self-RAG](https://arxiv.org/abs/2310.11511) inference loop
on top of an off-the-shelf chat model. The paper fine-tunes a model to emit reflection
tokens; here the same decisions are requested from the API as structured labels.

## The loop

One segment is one sentence. Repeat until a segment is marked final or `--max-steps`
is reached:

1. **Retrieve decision.** Given the question and the answer so far, the model outputs
   `Retrieve` in {`yes`, `no`, `continue`}:
   - `yes`: fetch the `--top-k` nearest chunks for a query the model writes;
   - `continue`: reuse the chunks from the previous step (treated as `yes` when there
     are none);
   - `no`: write the next sentence without passages.
2. **One candidate per chunk.** For each chunk the model writes one candidate next
   sentence from that chunk alone and labels it:
   - `ISREL`: `relevant` or `irrelevant` (does the chunk help answer the question);
   - `ISSUP`: `fully_supported`, `partially_supported` or `no_support`;
   - `ISUSE`: usefulness from 1 to 5;
   - `is_final`: whether the answer is complete after this sentence.
3. **Gate and score.** Candidates that are irrelevant or unsupported are rejected. The
   rest are scored `w_rel * rel + w_sup * sup + w_use * use`, with `rel` in {0, 1},
   `sup` in {0, 0.5, 1} and `use = (ISUSE - 1) / 4`.
4. **Select.** The best candidate is appended to the answer with its chunk id as a
   citation. If every candidate is rejected, the chunks are dropped and the model
   writes a sentence without passages (it is told to say it cannot answer rather than
   guess document facts).

With `--beam-size B` greater than 1, step 4 keeps the `B` best partial answers
instead of one, expands each of them in the next step, and returns the best at the
end. Beams are ranked by mean segment score so a longer answer is not preferred just
for having more segments.

## Setup and usage

```bash
pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your environment (`export OPENAI_API_KEY=...`, or
`$env:OPENAI_API_KEY="..."` in PowerShell). All commands run from this folder.

Build the index from the bundled knowledge base (three short policy documents in `kb/`):

```bash
python main.py ingest --docs kb --out faiss_index
```

`ingest` reads `.txt`, `.md` and `.pdf` files, splits them into overlapping
character chunks, embeds them and writes `vectors.faiss` plus `meta.json` to `--out`.
Rebuild the index when the documents or embedding settings change.

Ask a question:

```bash
python main.py ask --index faiss_index --trace "Which company services require MFA?"
python main.py ask --index faiss_index --beam-size 2 "What are the password rules?"
```

With `--trace`, each step prints the retrieval decision and query, a table with one
row per candidate (chunk id, `ISREL`, `ISSUP`, `ISUSE`, score, accepted or rejected)
and the selected sentence. In beam mode it also prints the beams kept after each
step. Without `--trace` only the answer is printed.

### Flags

`ingest`:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--docs` | required | Folder of documents to index |
| `--out` | required | Folder to write the index to |
| `--chunk-chars` | 3000 | Chunk size in characters |
| `--overlap-chars` | 300 | Overlap between chunks; must be smaller than the chunk size |
| `--embed-model` | `text-embedding-3-large` | Embedding model |
| `--embed-dimensions` | 1024 | Embedding dimensions |

`ask`:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--index` | required | Folder written by `ingest` |
| `--model` | `gpt-4o-mini` | Chat model (must support structured outputs) |
| `--top-k` | 3 | Chunks retrieved per step; each one gets a candidate |
| `--max-steps` | 10 | Maximum number of sentences |
| `--beam-size` | 1 | 1 is greedy; larger values run segment-level beam search |
| `--trace` | off | Print decisions, critique tables and selections |
| `--temperature` | 0.0 | Sampling temperature for every call |
| `--w-rel`, `--w-sup`, `--w-use` | 1.0, 2.0, 1.0 | Score weights |
| `--no-require-relevant` | gate on | Do not reject `irrelevant` candidates |
| `--no-require-supported` | gate on | Do not reject `no_support` candidates |
| `--max-retries`, `--retry-base-delay` | 3, 0.5 | Exponential backoff for rate-limit, connection and 5xx errors |

`--per-step-passages` from earlier versions is still accepted and caps `--top-k`.

## Differences from the paper

- **No trained reflection tokens.** The paper fine-tunes the generator to emit
  `Retrieve`, `ISREL`, `ISSUP` and `ISUSE` tokens and scores candidates with the
  normalized probability of the desirable token. Here the labels are prompted
  structured outputs from a general chat model, mapped to fixed values, so the
  score is coarse and self-reported.
- **No generation probability in the score.** The paper adds the critique score to
  the segment's language-model probability; this version ranks by the critique alone.
- **Different default weights.** The paper's defaults are 1.0 for `ISREL`, 1.0 for
  `ISSUP` and 0.5 for `ISUSE`. The defaults here are 1.0, 2.0 and 1.0, which favour
  support more strongly because the labels are discrete; pass
  `--w-rel 1 --w-sup 1 --w-use 0.5` for the paper's ratio.
- **Hard gates by default.** Rejecting irrelevant and unsupported candidates is an
  optional hard constraint in the paper and the default here.
- **Retrieval decision is a label, not a threshold.** The paper retrieves when the
  probability of `Retrieve=Yes` exceeds a threshold; here the model's choice is used
  directly.
- **Beam ranking.** Beams are ranked by mean segment score rather than a cumulative
  score, and the default is greedy (`--beam-size 1`); the paper's default beam width is 2.
- **Cost.** Candidates are generated with one API call per chunk, sequentially, plus
  one call per step for the retrieval decision.
- Retrieval is OpenAI embeddings with exact inner-product search in FAISS over
  character chunks; the paper uses Contriever over Wikipedia passages. No paper
  dataset or evaluation is included.

## Tests

```bash
python -m pytest tests -q
```

The tests use synthetic passages and a stubbed model: selection, gating, score
weights, beam ordering, retrieval-decision handling, retry behaviour, chunking and
index metadata. They need `openai`, `pydantic` and `pytest`, and make no API calls.
