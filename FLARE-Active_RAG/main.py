"""
FLARE: Forward-Looking Active REtrieval-Augmented Generation

API-based implementation of the FLARE retrieval loop (https://arxiv.org/abs/2305.06983).

FLARE generates a temporary next sentence, checks confidence, and retrieves 
BEFORE finalizing (forward-looking), not after generation.
"""

from __future__ import annotations

import os
import re
import json
import argparse
import math
import textwrap
from collections import Counter
from typing import Callable, List, Tuple, Optional, Dict

from openai import OpenAI, BadRequestError
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llama_index.retrievers.bm25 import BM25Retriever


# A period after one of these is not a sentence end: common abbreviations,
# single-letter initials ("J. K.", "U.S."), and list numbering at a line start.
_NOT_SENTENCE_END = re.compile(
    r"(?:\b(?:Dr|Mr|Mrs|Ms|Prof|St|Jr|Sr|vs|etc|No|Fig|e\.g|i\.e)|\b[A-Z]|(?:^|\n)\s*\d+)\.$"
)


# Reply the model is asked to give when the answer needs no further sentences.
DONE = "[DONE]"


def first_sentence_end(text):
    """Return the index just past the first sentence terminator, or None if there is none."""
    for match in re.finditer(r"[.!?]+(?=\s|$)", text):
        if not _NOT_SENTENCE_END.search(text[:match.end()]):
            return match.end()
    return None


def sentence_confidence(text, token_probs, beta):
    """Return first sentence, its minimum probability, and a filtered query.

    Byte offsets keep API tokens aligned even when a Unicode character spans
    tokens. Misaligned or missing probabilities trigger conservative retrieval.
    """
    end = first_sentence_end(text) or len(text)
    sentence = text[:end].strip()
    if not sentence:
        return "", None, ""
    if not token_probs:
        return sentence, None, sentence
    raw = text.encode("utf-8")
    if b"".join(piece for piece, _ in token_probs) != raw:
        return sentence, None, sentence
    limit = len(text[:end].encode("utf-8"))
    offset, probs, query = 0, [], []
    for piece, prob in token_probs:
        if offset >= limit:
            break
        selected = piece[:limit - offset]
        if selected.strip():
            probs.append(prob)
        query.append(selected if prob >= beta else b" ")
        offset += len(piece)
    filtered = b"".join(query).decode("utf-8", errors="ignore")
    return sentence, min(probs) if probs else None, " ".join(filtered.split())


class FLARE:
    """
    FLARE: Forward-Looking Active REtrieval-Augmented Generation
    
    Paper algorithm:
    1. Generate temporary next sentence (looking ahead)
    2. Check token probabilities - if low confidence, trigger retrieval
    3. Use temporary sentence as query (FLARE-direct) or formulate question (FLARE-instruct)
    4. Retrieve relevant documents
    5. Regenerate sentence with retrieved context
    6. Append to output and repeat
    """
    
    def __init__(
        self,
        client: OpenAI,
        retriever: BM25Retriever,
        *,
        model: str = "gpt-4o-mini",
        theta: float = 0.4,  # retrieval threshold; paper Table 9 uses 0.4 or 0.8
        beta: float = 0.4,   # masking threshold; paper Table 9 uses 0.4
        max_steps: int = 10,
        temperature: float = 0.0,
    ):
        self.client = client
        self.retriever = retriever
        self.model = model
        self.theta = theta
        self.beta = beta
        self.max_steps = max_steps
        self.temperature = temperature

    def _request_sentence(self, prompt, max_tokens, temperature, get_logprobs):
        """Retry a token-limited fragment once with a doubled budget.

        If the sentence is still unfinished the fragment is returned as is, so
        one over-long sentence degrades the answer instead of aborting the run.
        """
        for budget in (max_tokens, max_tokens * 2):
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=budget,
                logprobs=get_logprobs,
                top_logprobs=1 if get_logprobs else None,
            )
            choice = response.choices[0]
            text = choice.message.content or ""
            if choice.finish_reason != "length" or first_sentence_end(text) is not None:
                break
        return response

    def _call_llm(
        self,
        prompt: str,
        max_tokens: int = 100,
        temperature: Optional[float] = None,
        get_logprobs: bool = False,
    ) -> Tuple[str, Optional[List[Tuple[bytes, float]]], bool]:
        """
        Call LLM and retain token bytes and probabilities for sentence alignment.

        Returns:
            (response_text, token_probabilities or None, finished), where
            finished is True when the model stopped on its own rather than
            at the token limit.
        """
        temp = temperature if temperature is not None else self.temperature
        
        try:
            # Try chat completions with logprobs (GPT-4 and newer models support this)
            r = self._request_sentence(prompt, max_tokens, temp, get_logprobs)
            response_text = r.choices[0].message.content or ""
            finished = r.choices[0].finish_reason == "stop"

            token_probs = None
            if get_logprobs and hasattr(r.choices[0], 'logprobs') and r.choices[0].logprobs:
                try:
                    logprobs_content = r.choices[0].logprobs.content
                    if logprobs_content:
                        # Get token probabilities (exp of log probability)
                        probs = []
                        for token_data in logprobs_content:
                            if hasattr(token_data, 'logprob') and token_data.logprob is not None:
                                raw = getattr(token_data, "bytes", None)
                                piece = bytes(raw) if raw is not None else token_data.token.encode("utf-8")
                                probs.append((piece, math.exp(token_data.logprob)))
                        if probs:
                            token_probs = probs
                except (AttributeError, TypeError, ValueError, OverflowError):
                    token_probs = None
            
            return response_text, token_probs, finished
                        
        except BadRequestError as e:
            # Retry only an unsupported logprob request, not auth/rate/server errors.
            if not get_logprobs or "logprob" not in str(e).lower():
                raise
            try:
                r = self._request_sentence(prompt, max_tokens, temp, False)
                response_text = r.choices[0].message.content or ""
                return response_text, None, r.choices[0].finish_reason == "stop"
            except Exception:
                raise e
    
    def _retrieve_documents(self, query: str) -> List[Tuple[str, str]]:
        """Retrieve (source name, text) pairs for a query"""
        if not query or not query.strip():
            return []
        results = self.retriever.retrieve(query)
        return [(self._node_source(node.node), self._node_to_text(node.node)) for node in results]

    def _node_source(self, node) -> str:
        """Name the file a node came from (used only for tracing)"""
        meta = getattr(node, "metadata", None) or {}
        return meta.get("file_name") or "document"
    
    def _node_to_text(self, node) -> str:
        """Extract text from a node"""
        try:
            return node.get_content(metadata_mode="none")
        except (TypeError, AttributeError):
            return node.get_content() if hasattr(node, 'get_content') else str(node)
    
    def _format_context(self, documents: List[str], max_chars: int = 3000) -> str:
        """Format retrieved documents as context"""
        if not documents:
            return ""
        
        context_parts = []
        total_chars = 0
        
        for i, doc in enumerate(documents):
            # Truncate the document that crosses the budget instead of dropping it.
            doc_text = doc.strip()[:max_chars - total_chars]
            if not doc_text:
                break
            context_parts.append(f"[Document {i+1}]\n{doc_text}\n")
            total_chars += len(doc_text)
        
        return "\n".join(context_parts).strip()
    
    def generate(
        self,
        question: str,
        initial_context: Optional[str] = None,
        on_step: Optional[Callable[[dict], None]] = None,
    ) -> str:
        """
        Generate an answer with forward-looking, sentence-level retrieval.

        Algorithm:
        1. Generate temporary next sentence (forward-looking)
        2. Check confidence - if low, retrieve
        3. Regenerate with retrieved context
        4. Append to final answer
        5. Repeat until the model finishes, repeats itself, or max_steps is hit

        on_step, if given, receives one dict per step describing the draft
        sentence, its confidence, the retrieval decision and the final sentence.
        """
        # Initial retrieval
        if initial_context is None:
            initial_docs = self._retrieve_documents(question)
            initial_context = self._format_context([text for _, text in initial_docs])

        # Base prompt without retrieved context (post-bootstrap)
        base_prompt_no_ctx = f"""Answer the following question in a few sentences.

Question: {question}

Answer:"""

        # Bootstrap prompt with initial retrieval (only for first step)
        base_prompt_bootstrap = f"""Answer the following question in a few sentences based on the provided context.

Context:
{initial_context}

Question: {question}

Answer:"""

        sentences: List[str] = []

        for step in range(self.max_steps):
            final_answer = " ".join(sentences)
            # Use bootstrap context only on the first step; afterward no retrieved context in draft
            if step == 0:
                current_prompt = base_prompt_bootstrap
            else:
                current_prompt = base_prompt_no_ctx
            if final_answer:
                # A chat model restarts the answer when handed a bare prefix, so
                # ask for the missing part explicitly and give it a way to stop.
                current_prompt += (
                    f" {final_answer}\n\nThe answer above may already be complete. Reply with only "
                    f"{DONE} if it answers the question; otherwise reply with only the sentences "
                    "still needed to answer it."
                )

            # Step 1: Generate temporary next sentence (FORWARD-LOOKING)
            temp_text, token_probs, finished = self._call_llm(
                current_prompt,
                max_tokens=50,
                get_logprobs=True,
            )

            next_sentence, min_prob, filtered_query = sentence_confidence(
                temp_text, token_probs, self.beta
            )
            # Empty continuation or the stop marker: the model has nothing more to add.
            if not next_sentence or DONE in next_sentence:
                break
            # The model stopped by itself right after this sentence, so it is the last one.
            is_last = finished and temp_text.strip() == next_sentence
            info = {"step": step + 1, "draft": next_sentence, "min_prob": min_prob,
                    "retrieve": False, "query": "", "sources": [], "sentence": next_sentence}
            # Without aligned logprobs, retrieve conservatively rather than guess
            # confidence from hedging words.
            should_retrieve = min_prob is None or min_prob < self.theta
            if should_retrieve:
                query = filtered_query if min_prob is not None else next_sentence
                # All tokens may be uncertain; the question is a safer fallback.
                if not re.search(r"\w", query):
                    query = question
                retrieved_docs = self._retrieve_documents(query)
                info.update(retrieve=True, query=query, sources=[source for source, _ in retrieved_docs])
                if retrieved_docs:
                    retrieved_context = self._format_context([text for _, text in retrieved_docs], max_chars=2000)

                    # Regenerate with retrieved context
                    regen_prompt = f"""Based on the following context, complete the sentence naturally and accurately.

Context:
{retrieved_context}

Question: {question}
Previous answer: {final_answer if final_answer else "(none)"}

Complete the next sentence:"""

                    regenerated, _, _ = self._call_llm(
                        regen_prompt,
                        max_tokens=50,
                        temperature=0.0,
                    )
                    regenerated = regenerated.strip()

                    if regenerated:
                        # Keep only the first sentence, terminator included
                        next_sentence = regenerated[:first_sentence_end(regenerated)].strip()

            # A repeated sentence means generation is looping; stop without appending it.
            if next_sentence in sentences:
                break

            # Step 5: Append finalized sentence to answer
            sentences.append(next_sentence)
            info["sentence"] = next_sentence
            if on_step:
                on_step(info)

            if is_last:
                break

        return " ".join(sentences)


def build_retriever(
    data_dir: str,
    top_k: int = 5,
    chunk_size: int = 512,
    chunk_overlap: int = 20,
) -> BM25Retriever:
    """Build BM25 retriever from data directory"""
    from llama_index.core import SimpleDirectoryReader
    from llama_index.core.node_parser import SentenceSplitter
    from llama_index.retrievers.bm25 import BM25Retriever

    if top_k < 1:
        raise ValueError("top_k must be positive")
    docs = SimpleDirectoryReader(data_dir, recursive=True).load_data()
    nodes = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap).get_nodes_from_documents(docs)
    if not nodes:
        raise ValueError("No document chunks found")
    # Ensure top_k doesn't exceed number of nodes
    actual_top_k = min(top_k, len(nodes))
    if actual_top_k < top_k:
        print(f"Warning: Requested top_k={top_k} but only {len(nodes)} nodes available. Using top_k={actual_top_k}")
    return BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=actual_top_k)


def load_questions(filepath: str) -> List[Dict[str, str]]:
    """Load questions from JSONL file. Expected format: {"question": "...", "answer": "..."}"""
    questions = []
    if os.path.exists(filepath):
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    questions.append(json.loads(line))
    return questions


def token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 between a generated answer and a reference answer."""
    pred = re.findall(r"\w+", prediction.lower())
    ref = re.findall(r"\w+", reference.lower())
    overlap = sum((Counter(pred) & Counter(ref)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def print_step(info: dict, theta: float, width: int = 100) -> None:
    """Print one FLARE step: draft, confidence, retrieval decision, final sentence."""
    def show(label, text):
        print(textwrap.fill(f"{label}{text}", width=width, subsequent_indent=" " * len(label)))

    show(f"[step {info['step']}] draft:    ", info["draft"])
    if info["min_prob"] is None:
        confidence = "no usable token probabilities"
    else:
        relation = "<" if info["min_prob"] < theta else ">="
        confidence = f"min token prob {info['min_prob']:.2f} {relation} theta {theta:.2f}"
    if not info["retrieve"]:
        print(f"         decision: {confidence} -> SKIP retrieval, keep draft")
        return
    print(f"         decision: {confidence} -> RETRIEVE")
    show("         query:    ", info["query"])
    show("         sources:  ", ", ".join(info["sources"]) or "(none)")
    show("         rewrite:  ", info["sentence"])


def main():
    parser = argparse.ArgumentParser(description="FLARE: Forward-Looking Active REtrieval")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Answer command
    answer_parser = subparsers.add_parser("answer", help="Answer a question using FLARE")
    answer_parser.add_argument("--data_dir", required=True, help="Directory containing knowledge base documents")
    answer_parser.add_argument("--question", required=True, help="Question to answer")
    answer_parser.add_argument("--trace", action="store_true", help="Print each step: draft, confidence, retrieval, rewrite")

    # Test command
    test_parser = subparsers.add_parser("test", help="Score FLARE on a JSONL question set")
    test_parser.add_argument("--data_dir", default="data", help="Directory containing knowledge base documents")
    test_parser.add_argument("--questions", default="test_questions.jsonl", help="Path to questions JSONL file")
    test_parser.add_argument("--out", help="Write per-question results to this JSONL file")

    for sub in (answer_parser, test_parser):
        sub.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-4o-mini"), help="Model to use")
        sub.add_argument("--top_k", type=int, default=3, help="Number of documents to retrieve")
        sub.add_argument("--theta", type=float, default=0.4, help="Confidence threshold theta (paper: 0.4/0.8)")
        sub.add_argument("--beta", type=float, default=0.4, help="Masking threshold beta (paper: 0.4)")
        sub.add_argument("--max_steps", type=int, default=10, help="Max generated sentences")

    args = parser.parse_args()

    if args.command == "test":
        questions = load_questions(args.questions)
        if not questions:
            print(f"No questions found in {args.questions}")
            return

    flare = FLARE(
        client=OpenAI(),
        retriever=build_retriever(args.data_dir, top_k=args.top_k),
        model=args.model,
        theta=args.theta,
        beta=args.beta,
        max_steps=args.max_steps,
    )

    if args.command == "answer":
        on_step = (lambda info: print_step(info, args.theta)) if args.trace else None
        answer = flare.generate(args.question, on_step=on_step)
        print("\n" + textwrap.fill(f"Answer: {answer}", width=100) if args.trace else answer)

    elif args.command == "test":
        print(f"Testing FLARE with {len(questions)} questions (model={args.model}, theta={args.theta})\n")
        results = []
        for i, q_data in enumerate(questions, 1):
            steps: List[dict] = []
            answer = flare.generate(q_data["question"], on_step=steps.append)
            results.append({
                "question": q_data["question"],
                "reference": q_data["answer"],
                "answer": answer,
                "f1": round(token_f1(answer, q_data["answer"]), 3),
                "sentences": len(steps),
                "retrievals": sum(step["retrieve"] for step in steps),
            })
            row = results[-1]
            print(f"[{i}/{len(questions)}] {row['question']}")
            print(f"  answer: {answer}")
            print(f"  F1={row['f1']:.3f}  sentences={row['sentences']}  retrievals={row['retrievals']}\n")

        sentences = sum(row["sentences"] for row in results)
        retrievals = sum(row["retrievals"] for row in results)
        mean_f1 = sum(row["f1"] for row in results) / len(results)
        print(f"Mean token F1: {mean_f1:.3f} over {len(results)} questions")
        print(f"Retrieval triggered on {retrievals}/{sentences} generated sentences")
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                for row in results:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
