from __future__ import annotations

import argparse
import os
import textwrap

from openai import OpenAI

from kb_index import FaissKB
from selfrag import SelfRAG


def make_client() -> OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENAI_API_KEY environment variable")
    return OpenAI(api_key=api_key)


def cmd_ingest(args: argparse.Namespace) -> None:
    if args.chunk_chars < 1 or not 0 <= args.overlap_chars < args.chunk_chars:
        raise SystemExit("--chunk-chars must be positive and --overlap-chars must be >= 0 and smaller than --chunk-chars")
    client = make_client()
    FaissKB.build(
        client=client,
        docs_dir=args.docs,
        out_dir=args.out,
        embed_model=args.embed_model,
        embed_dimensions=args.embed_dimensions,
        chunk_chars=args.chunk_chars,
        overlap_chars=args.overlap_chars,
    )


def cmd_ask(args: argparse.Namespace) -> None:
    client = make_client()
    kb = FaissKB.load(client=client, index_dir=args.index)

    rag = SelfRAG(
        client=client,
        kb=kb,
        model=args.model,
        # --per-step-passages is a deprecated alias from when retrieval and scoring sizes differed
        top_k=min(args.top_k, args.per_step_passages or args.top_k),
        max_steps=args.max_steps,
        temperature=args.temperature,
        w_rel=args.w_rel,
        w_sup=args.w_sup,
        w_use=args.w_use,
        require_relevant=args.require_relevant,
        require_supported=args.require_supported,
        max_retries=args.max_retries,
        retry_base_delay=args.retry_base_delay,
    )

    if not args.trace:
        print(rag.answer(args.question, beam_size=args.beam_size))
        return
    wrap = lambda line: print(textwrap.fill(line, width=100, subsequent_indent="    "))
    answer = rag.answer(args.question, beam_size=args.beam_size, trace=wrap)
    print()
    wrap(f"Answer: {answer}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest")
    ing.add_argument("--docs", required=True)
    ing.add_argument("--out", required=True)
    ing.add_argument("--chunk-chars", type=int, default=3000)
    ing.add_argument("--overlap-chars", type=int, default=300)
    ing.add_argument("--embed-model", type=str, default="text-embedding-3-large")
    ing.add_argument("--embed-dimensions", type=int, default=1024)
    ing.set_defaults(func=cmd_ingest)

    ask = sub.add_parser("ask")
    ask.add_argument("--index", required=True)
    ask.add_argument("--model", type=str, default="gpt-4o-mini")
    ask.add_argument("--top-k", type=int, default=3, help="passages retrieved per step; each gets one candidate")
    ask.add_argument("--per-step-passages", type=int, help=argparse.SUPPRESS)
    ask.add_argument("--max-steps", type=int, default=10, help="maximum number of sentences")
    ask.add_argument("--beam-size", type=int, default=1, help="1 = greedy; >1 = segment-level beam search")
    ask.add_argument("--trace", action="store_true",
                     help="print each step: retrieval decision, critique table per candidate, selected segment")
    ask.add_argument("--temperature", type=float, default=0.0)

    # scoring weights
    ask.add_argument("--w-rel", type=float, default=1.0)
    ask.add_argument("--w-sup", type=float, default=2.0)
    ask.add_argument("--w-use", type=float, default=1.0)

    # gates
    ask.add_argument("--require-relevant", action="store_true", default=True)
    ask.add_argument("--no-require-relevant", action="store_false", dest="require_relevant")
    ask.add_argument("--require-supported", action="store_true", default=True)
    ask.add_argument("--no-require-supported", action="store_false", dest="require_supported")

    # retries
    ask.add_argument("--max-retries", type=int, default=3)
    ask.add_argument("--retry-base-delay", type=float, default=0.5)

    ask.add_argument("question")
    ask.set_defaults(func=cmd_ask)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
