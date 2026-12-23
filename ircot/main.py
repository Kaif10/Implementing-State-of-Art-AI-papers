"""IRCoT: interleave BM25 retrieval with chain-of-thought steps (https://arxiv.org/abs/2212.10509)."""

from __future__ import annotations

import os, re, json, random, argparse
import textwrap
import warnings
from collections import Counter
from statistics import mean
from typing import List, Optional

# Suppress "resource module not available on Windows" warning
# This is harmless - llama-index dependencies try to import Unix-only resource module
warnings.filterwarnings("ignore", message=".*resource module.*", category=ImportWarning)

from openai import OpenAI
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llama_index.retrievers.bm25 import BM25Retriever


SENT_END = re.compile(r"[.?!]+(?=\s|$)")
# A period after one of these does not end a sentence: common abbreviations
# ("St. Louis") and single-letter initials ("William A. Wellman", "U.S.").
NOT_SENT_END = re.compile(r"\b(?:Dr|Mr|Mrs|Ms|Prof|St|Jr|Sr|vs|etc|No|e\.g|i\.e|[A-Z])\.$")
ANSWER_RE = re.compile(r"answer is\b:?\s*(.*)", flags=re.IGNORECASE | re.DOTALL)


# ---------------- IO ----------------

def read_jsonl(path: str) -> List[dict]:
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------- LlamaIndex BM25 ----------------

def build_retriever(
    data_dir: str,
    top_k: int,
    chunk_size: int = 512,
    chunk_overlap: int = 20,
) -> BM25Retriever:
    from llama_index.core import SimpleDirectoryReader
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.retrievers.bm25 import BM25Retriever

    if top_k < 1:
        raise ValueError("top_k must be positive")
    docs = SimpleDirectoryReader(data_dir, recursive=True).load_data()
    nodes = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap).get_nodes_from_documents(docs)
    if not nodes:
        raise ValueError("No document chunks found")
    return BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=min(top_k, len(nodes)))


# ---------------- Prompt formatting (paper template) ----------------

def first_sentence(s: str) -> str:
    s = " ".join((s or "").strip().split())
    for m in SENT_END.finditer(s):
        if not NOT_SENT_END.search(s[: m.end()]):
            return s[: m.end()]
    return s


def extract_answer(text: str) -> str:
    """Return what follows "answer is" (colon optional), or the whole text if absent."""
    m = ANSWER_RE.search(text or "")
    if not m:
        return (text or "").strip()
    return first_sentence(m.group(1)).rstrip(".").strip()


def node_text(node) -> str:
    try:
        return node.get_content(metadata_mode="none")
    except TypeError:
        return node.get_content()


def node_title(node) -> str:
    meta = getattr(node, "metadata", {}) or {}
    return meta.get("file_name") or meta.get("source") or "Document"


def fmt_nodes(nodes: List, max_chars: int = 12000) -> str:
    out, n = [], 0
    for node in nodes:
        title = node_title(node)
        txt = node_text(node).strip()
        chunk = f"Wikipedia Title: {title}\n{txt}\n"
        if n + len(chunk) > max_chars:
            break
        out.append(chunk)
        n += len(chunk)
    return "\n".join(out).strip()


def fmt_demo(d: dict) -> str:
    # d: {"docs":[{"title","text"},...], "question":..., "cot":...}
    docs = "\n".join(f"Wikipedia Title: {x['title']}\n{x['text'].strip()}" for x in d["docs"])
    return f"{docs}\nQ: {d['question']}\nA: {d['cot'].strip()}\n"


# ---------------- OpenAI calls ----------------

# The paper prompts a completion model with the bare few-shot text. A chat model
# needs to be told to continue it instead of replying to it.
INSTRUCTIONS = (
    "Continue the text after the final 'A:' in the same style as the examples: each sentence "
    "states one fact, taken from the paragraphs given for the final question, that is needed to "
    "answer it, and the last sentence is 'So the answer is: <answer>.' Output only the continuation."
)


def llm(client: OpenAI, model: str, prompt: str, temp: float, max_tokens: int) -> str:
    r = client.responses.create(
        model=model,
        instructions=INSTRUCTIONS,
        input=prompt,
        temperature=temp,
        max_output_tokens=max_tokens,
    )
    return (r.output_text or "").strip()


# ---------------- IRCoT core ----------------

def ircot_answer(
    Q: str,
    retriever: BM25Retriever,
    demos: List[dict],
    client: OpenAI,
    model: str,
    K: int,
    max_steps: int = 8,
    doc_cap: int = 15,
    max_ctx_chars: int = 12000,
    trace: bool = False,
) -> str:
    # set per-step retrieval size
    if K < 1:
        raise ValueError("K must be positive")
    # Keep the cap established when building a small demonstration corpus.
    retriever.similarity_top_k = min(K, retriever.similarity_top_k)

    demo_block = "\n".join(fmt_demo(d) for d in demos)

    P: List = []
    seen = set()

    def show(label: str, text: str) -> None:
        if trace:
            print(textwrap.fill(f"{label:<12}{text}", width=100, subsequent_indent=" " * 12))

    def add(label: str, retrieved) -> None:
        # paper: cap total collected paragraphs (stop adding when cap reached)
        new = []
        for nws in retrieved:
            if len(P) >= doc_cap:
                break
            n = nws.node
            nid = getattr(n, "node_id", None) or getattr(n, "id_", None)
            if nid and nid not in seen:
                seen.add(nid)
                P.append(n)
                new.append(node_title(n))
        titles = ", ".join(node_title(nws.node) for nws in retrieved)
        show(label, f"{titles} -> new: {', '.join(new) or 'none'}")

    # initial retrieval
    add("[retrieve]", retriever.retrieve(Q))

    cot: List[str] = []
    stop = f"max_steps={max_steps} reached"

    for step in range(1, max_steps + 1):
        ctx = fmt_nodes(P, max_chars=max_ctx_chars)
        prior = " ".join(cot)
        prompt = demo_block + "\n" + f"{ctx}\nQ: {Q}\nA: {prior}".rstrip() + "\n"

        # model may generate multiple sentences; keep only the first
        Ti = first_sentence(llm(client, model, prompt, temp=0.2, max_tokens=120))
        if not Ti:
            stop = "empty reasoning step"
            break
        if Ti in cot:
            stop = "reasoning step repeated"
            break
        cot.append(Ti)
        show(f"[reason {step}]", Ti)

        if "answer is" in Ti.lower():
            stop = 'reasoning step contains "answer is"'
            break

        add("[retrieve]", retriever.retrieve(Ti))

    show("[stop]", f"{stop}; {len(P)} paragraphs collected in {len(cot)} steps")

    # Reader (as in the paper): a separate CoT pass over all collected paragraphs
    # produces the final answer, whether or not the loop reached one itself.
    ctx = fmt_nodes(P, max_chars=max_ctx_chars)
    reader_prompt = demo_block + "\n" + f"{ctx}\nQ: {Q}\nA:"
    out = llm(client, model, reader_prompt, temp=0.0, max_tokens=256)
    show("[reader]", " ".join(out.split()))
    return extract_answer(out)


# ---------------- Demo construction (gold + M distractors, shuffled) ----------------

def build_demo_sets(
    source_jsonl: str,
    out_dir: str,
    n_demos: int,
    Ms: List[int],
    seeds: List[int],
) -> None:
    """
    source_jsonl lines must contain:
      {
        "question": "...",
        "cot": ".... answer is: ...",
        "gold_docs": [{"title":"...","text":"..."}, ...],
        "distractor_docs": [{"title":"...","text":"..."}, ...]
      }
    """
    examples = read_jsonl(source_jsonl)
    if not examples:
        raise ValueError("No examples in source_jsonl")

    if n_demos > len(examples):
        print(f"warning: n_demos={n_demos} but {source_jsonl} has only {len(examples)} examples; using all of them")

    os.makedirs(out_dir, exist_ok=True)

    for M in Ms:
        for seed in seeds:
            rng = random.Random(seed)
            chosen = rng.sample(examples, k=min(n_demos, len(examples)))

            demos = []
            for i, ex in enumerate(chosen):
                gold = list(ex["gold_docs"])
                pool = list(ex["distractor_docs"])
                if len(pool) < M:
                    raise ValueError(f"Example has {len(pool)} distractors but M={M}")

                local = random.Random(seed * 10_000 + i)
                distractors = local.sample(pool, k=M)

                docs = gold + distractors
                local.shuffle(docs)  # shuffled + concatenated

                demos.append({"docs": docs, "question": ex["question"], "cot": ex["cot"]})

            write_json(os.path.join(out_dir, f"demos_M{M}_seed{seed}.json"), demos)
            print(f"wrote {out_dir}/demos_M{M}_seed{seed}.json")


# ---------------- K/M sweep (avg over 3 demo sets) ----------------

def norm(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return " ".join(s.split())


def em(pred: str, gold: str) -> int:
    return int(norm(pred) == norm(gold))


def f1(pred: str, gold: str) -> float:
    """Token-level F1 over normalized tokens (the usual multi-hop QA answer metric)."""
    p, g = norm(pred).split(), norm(gold).split()
    overlap = sum((Counter(p) & Counter(g)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(g)
    return 2 * precision * recall / (precision + recall)


def validate_eval_split(dev: List[dict], demos: List[dict]) -> None:
    """Reject development data that leaks into the few-shot demonstrations.

    Checks, after normalization: duplicate or shared questions, a development
    answer appearing in any demonstration paragraph or CoT, and a demonstration
    paragraph taken from a development supporting document. These are exact
    overlap checks, not a semantic leakage detector.
    """
    if not dev:
        raise ValueError("Development set must not be empty")
    questions = [norm(row["question"]) for row in dev]
    if any(not q for q in questions) or len(set(questions)) != len(questions):
        raise ValueError("Development questions must be nonempty and unique")
    overlap = set(questions) & {norm(row["question"]) for row in demos}
    if overlap:
        raise ValueError("Evaluation/demo question overlap: " + "; ".join(sorted(overlap)))

    demo_docs = [doc for demo in demos for doc in demo.get("docs", [])]
    demo_text = [f" {norm(doc['text'])} " for doc in demo_docs] + [f" {norm(d.get('cot', ''))} " for d in demos]
    demo_titles = {norm(doc["title"]) for doc in demo_docs}
    for row in dev:
        answer = norm(row.get("answer", ""))
        if answer and any(f" {answer} " in text for text in demo_text):
            raise ValueError(f"Evaluation answer appears in a demo: {row['answer']}")
        shared = demo_titles & {norm(name) for name in row.get("supporting_documents", [])}
        if shared:
            raise ValueError("Evaluation supporting document used in a demo: " + "; ".join(sorted(shared)))


def tune_km(
    data_dir: str,
    dev_jsonl: str,
    demos_dir: str,
    model: str,
    max_examples: int,
    Ks: Optional[List[int]] = None,
    Ms: Optional[List[int]] = None,
    seeds: Optional[List[int]] = None,
    out: Optional[str] = None,
) -> None:
    if max_examples < 1:
        raise ValueError("max_examples must be positive")
    dev = read_jsonl(dev_jsonl)[:max_examples]

    Ks = Ks or [2, 4, 6, 8]
    Ms = Ms or [1, 2, 3]
    seeds = seeds or [0, 1, 2]  # paper: average over 3 demo sets

    # Check all splits before initializing a client or making any API calls.
    demo_sets = {}
    for M in Ms:
        for seed in seeds:
            demos = load_json(os.path.join(demos_dir, f"demos_M{M}_seed{seed}.json"))
            validate_eval_split(dev, demos)
            demo_sets[M, seed] = demos
    client = OpenAI()

    best = (-1.0, None)
    rows = []

    for K in Ks:
        retriever = build_retriever(data_dir, top_k=K)
        for M in Ms:
            em_scores, f1_scores = [], []
            for seed in seeds:
                demos = demo_sets[M, seed]

                hits, f1s = [], []
                for ex in dev:
                    pred = ircot_answer(
                        Q=ex["question"],
                        retriever=retriever,
                        demos=demos,
                        client=client,
                        model=model,
                        K=K,
                    )
                    hits.append(em(pred, ex["answer"]))
                    f1s.append(f1(pred, ex["answer"]))
                    rows.append({"K": K, "M": M, "seed": seed, "question": ex["question"], "gold": ex["answer"],
                                 "prediction": pred, "em": hits[-1], "f1": round(f1s[-1], 3)})
                em_scores.append(mean(hits))
                f1_scores.append(mean(f1s))

            avg, avg_f1 = mean(em_scores), mean(f1_scores)
            print(f"K={K} M={M} seed_EM={['%.3f' % x for x in em_scores]} EM={avg:.3f} F1={avg_f1:.3f}")
            if avg > best[0]:
                best = (avg, {"K": K, "M": M, "F1": avg_f1, "seed_EM": em_scores})

    print("\nBEST:", {"EM": best[0], **(best[1] or {})})
    if out:
        with open(out, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"wrote {out}")


# ---------------- CLI ----------------

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("build-demos")
    p1.add_argument("--source", required=True, help="demos_source.jsonl")
    p1.add_argument("--out_dir", required=True)
    p1.add_argument("--n_demos", type=int, default=3)
    p1.add_argument("--Ms", type=int, nargs="+", default=[1, 2, 3])
    p1.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])

    p2 = sub.add_parser("tune")
    p2.add_argument("--data_dir", required=True)
    p2.add_argument("--dev", required=True, help="dev.jsonl with {question, answer}")
    p2.add_argument("--demos_dir", required=True)
    p2.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    p2.add_argument("--max_examples", type=int, default=50)
    p2.add_argument("--Ks", type=int, nargs="+", default=[2, 4, 6, 8], help="retrieval sizes to sweep")
    p2.add_argument("--Ms", type=int, nargs="+", default=[1, 2, 3], help="distractor counts to sweep")
    p2.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="demo sets to average over")
    p2.add_argument("--out", help="write per-question predictions to this JSONL file")

    p3 = sub.add_parser("answer")
    p3.add_argument("--data_dir", required=True)
    p3.add_argument("--demos", required=True, help="path to demos_M{M}_seed{seed}.json")
    p3.add_argument("--question", required=True)
    p3.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    p3.add_argument("--K", type=int, default=4)
    p3.add_argument("--trace", action="store_true", help="print retrieved titles, each CoT step and the stop reason")

    args = ap.parse_args()

    if args.cmd == "build-demos":
        build_demo_sets(args.source, args.out_dir, args.n_demos, args.Ms, args.seeds)

    elif args.cmd == "tune":
        tune_km(args.data_dir, args.dev, args.demos_dir, args.model, args.max_examples,
                Ks=args.Ks, Ms=args.Ms, seeds=args.seeds, out=args.out)

    elif args.cmd == "answer":
        client = OpenAI()
        retriever = build_retriever(args.data_dir, top_k=args.K)
        demos = load_json(args.demos)
        ans = ircot_answer(args.question, retriever, demos, client, args.model, K=args.K, trace=args.trace)
        print(f"Answer: {ans}" if args.trace else ans)


if __name__ == "__main__":
    main()
