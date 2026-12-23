"""Critique validation, selection, beam search, retries and chunking with synthetic passages."""
import importlib.util
import pathlib
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai
from pydantic import ValidationError

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(name, stubs=()):
    """Import a project file; modules in `stubs` that are not installed are replaced by empty ones."""
    missing = {m: types.ModuleType(m) for m in stubs if importlib.util.find_spec(m) is None}
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    sys.modules.update(missing)
    try:
        with patch.object(sys, "path", [str(ROOT)] + sys.path):
            spec.loader.exec_module(module)
    finally:
        for m in missing:
            del sys.modules[m]
    return module


rag = load("selfrag")
# chunking and metadata are plain Python, so they are tested even without faiss/numpy installed
kb_index = load("kb_index", stubs=("faiss", "numpy"))


def passage(chunk_id):
    return SimpleNamespace(chunk_id=chunk_id, source=f"{chunk_id}.md", text=f"text of {chunk_id}")


def candidate(sentence, isrel="relevant", issup="fully_supported", isuse=5, is_final=True):
    return rag.PassageCandidate(sentence=sentence, critique=rag.CritiqueLabels(
        isrel=isrel, issup=issup, isuse=isuse, is_final=is_final))


def make_model(candidates, passages=("a", "b", "c"), decisions=None, **kwargs):
    """SelfRAG whose retrieval decision, retrieval and per-passage generation are scripted.

    `candidates` maps chunk id -> PassageCandidate (or a list of them, one per step).
    """
    searches = []
    kb = SimpleNamespace(search=lambda q, k: searches.append((q, k)) or [passage(c) for c in passages][:k])
    model = rag.SelfRAG(None, kb, model="test", **kwargs)
    decisions = iter(decisions or [])
    model.decide_retrieve = lambda q, draft, has_ctx: next(
        decisions, rag.RetrieveDecision(decision="yes", query="q"))
    def generate_candidate(question, draft, p):
        value = candidates[p.chunk_id]
        return value.pop(0) if isinstance(value, list) else value
    model.generate_candidate = generate_candidate
    model.generate_noctx = lambda *a: rag.NoCtxStep(sentence="Insufficient evidence.", isuse=1, is_final=True)
    model.searches = searches
    return model


class SelfRAGTests(unittest.TestCase):
    def test_schema_rejects_unknown_labels_and_string_boolean(self):
        valid = dict(isrel="relevant", issup="fully_supported", isuse=5, is_final=True)
        for key, value in [("isrel", "maybe"), ("issup", "unknown"), ("isuse", 6), ("is_final", "false")]:
            with self.assertRaises(ValidationError):
                rag.CritiqueLabels(**(valid | {key: value}))

    def test_gates_reject_irrelevant_and_unsupported_candidates(self):
        model = rag.SelfRAG(None, None, model="test")
        self.assertTrue(model._accept("relevant", "partially_supported"))
        self.assertFalse(model._accept("relevant", "no_support"))
        self.assertFalse(model._accept("irrelevant", "fully_supported"))
        self.assertFalse(model._accept("relevant", "unknown"))
        ungated = rag.SelfRAG(None, None, model="test", require_relevant=False, require_supported=False)
        self.assertTrue(ungated._accept("irrelevant", "no_support"))

    def test_score_is_the_weighted_sum_of_the_three_labels(self):
        model = rag.SelfRAG(None, None, model="test")  # defaults: w_rel=1, w_sup=2, w_use=1
        self.assertEqual(model._score("relevant", "fully_supported", 5), 4.0)
        self.assertEqual(model._score("relevant", "partially_supported", 3), 1 + 2 * 0.5 + 0.5)
        self.assertEqual(model._score("irrelevant", "no_support", 1), 0.0)
        weighted = rag.SelfRAG(None, None, model="test", w_rel=0.5, w_sup=3.0, w_use=4.0)
        self.assertEqual(weighted._score("relevant", "partially_supported", 2), 0.5 + 1.5 + 1.0)

    def test_beam_score_does_not_reward_length(self):
        self.assertEqual(rag.Beam(["a"], [], 4).mean_score,
                         rag.Beam(["a", "b"], [], 8).mean_score)

    def test_rejected_passages_fall_back_in_both_modes(self):
        passage = SimpleNamespace(chunk_id="p", source="p.txt", text="irrelevant")
        for beam_size in (1, 2):
            model = rag.SelfRAG(None, SimpleNamespace(search=lambda *a: [passage]), model="test")
            model.decide_retrieve = lambda *a, **kw: rag.RetrieveDecision(decision="yes", query="q")
            model.generate_candidate = lambda *a: rag.PassageCandidate(
                sentence="Unsupported.", critique=rag.CritiqueLabels(
                    isrel="irrelevant", issup="no_support", isuse=1, is_final=True))
            model.generate_noctx = lambda *a: rag.NoCtxStep(sentence="Insufficient evidence.", isuse=1, is_final=True)
            self.assertEqual(model.answer("q", beam_size=beam_size), "Insufficient evidence.")

    def test_greedy_selects_the_highest_scoring_accepted_candidate(self):
        model = make_model({
            "a": candidate("Partly right.", issup="partially_supported", isuse=3),
            "b": candidate("Best answer."),
            "c": candidate("Off topic but fluent.", isrel="irrelevant"),
        })
        lines = []
        self.assertEqual(model.answer("q", trace=lines.append), "Best answer. [b]")
        self.assertEqual(model.searches, [("q", 3)])
        rows = {line.split()[0]: line.split()[1:] for line in lines[2:5]}
        self.assertEqual(rows["a"], ["relevant", "partially_supported", "3", "2.50", "accepted"])
        self.assertEqual(rows["b"], ["relevant", "fully_supported", "5", "4.00", "accepted"])
        self.assertEqual(rows["c"], ["irrelevant", "fully_supported", "5", "3.00", "rejected"])
        self.assertEqual(lines[0], '[step 1] Retrieve=yes  query="q"')
        self.assertEqual(lines[5], "  selected [b]: Best answer.")
        self.assertTrue(all(len(line) <= 100 for line in lines))

    def test_greedy_tie_goes_to_the_higher_ranked_passage(self):
        model = make_model({"a": candidate("First."), "b": candidate("Second."), "c": candidate("Third.")})
        self.assertEqual(model.answer("q"), "First. [a]")

    def test_every_retrieved_passage_gets_a_candidate(self):
        seen = []
        model = make_model({}, passages=("a", "b", "c", "d"), top_k=4)
        model.generate_candidate = lambda q, d, p: seen.append(p.chunk_id) or candidate("S.")
        model.answer("q")
        self.assertEqual(seen, ["a", "b", "c", "d"])

    def test_continue_reuses_passages_and_rejected_passages_are_dropped(self):
        yes, cont = (rag.RetrieveDecision(decision=d, query=q) for d, q in (("yes", "q1"), ("continue", "")))
        model = make_model({"a": [candidate("One.", is_final=False), candidate("Two.")]},
                           passages=("a",), decisions=[yes, cont])
        self.assertEqual(model.answer("q"), "One. [a] Two. [a]")
        self.assertEqual(len(model.searches), 1)

        seen_ctx = []
        model = make_model({"a": candidate("Bad.", isrel="irrelevant")}, passages=("a",))
        steps = iter([rag.NoCtxStep(sentence="Filler.", isuse=1, is_final=False),
                      rag.NoCtxStep(sentence="Done.", isuse=1, is_final=True)])
        model.generate_noctx = lambda *a: next(steps)
        model.decide_retrieve = lambda q, draft, has_ctx: seen_ctx.append(has_ctx) or rag.RetrieveDecision(
            decision="yes", query="q")
        self.assertEqual(model.answer("q"), "Filler. Done.")
        self.assertEqual(seen_ctx, [False, False])

    def test_decide_retrieve_coerces_decision_and_query(self):
        model = rag.SelfRAG(None, None, model="test")
        def decide(decision, query, has_ctx):
            model._parse_with_retries = lambda **kw: rag.RetrieveDecision(decision=decision, query=query)
            out = model.decide_retrieve("the question", "", has_ctx=has_ctx)
            return out.decision, out.query
        self.assertEqual(decide("continue", "", False), ("yes", "the question"))
        self.assertEqual(decide("continue", "stale", True), ("continue", ""))
        self.assertEqual(decide("yes", "  ", False), ("yes", "the question"))
        self.assertEqual(decide("yes", " mfa policy ", True), ("yes", "mfa policy"))
        self.assertEqual(decide("no", "ignored", True), ("no", ""))

    def test_beam_keeps_the_top_scoring_paths_in_order(self):
        model = make_model({
            "a": candidate("Weak.", issup="partially_supported", isuse=1),   # 2.0
            "b": candidate("Strong."),                                        # 4.0
            "c": candidate("Middle.", isuse=3),                               # 3.5
        })
        lines = []
        self.assertEqual(model.answer("q", beam_size=2, trace=lines.append), "Strong. [b]")
        kept = [line for line in lines if line.startswith("  kept beam")]
        self.assertEqual(kept, ["  kept beam 1 (mean score 4.00, done): Strong. [b]",
                                "  kept beam 2 (mean score 3.50, done): Middle. [c]"])

    def test_beam_can_overtake_the_greedy_first_choice(self):
        # Step 1 scores A1 (4.0) above B1 (3.5). Step 2 is strong (4.0) only for B2 after B1 and
        # weak (2.0) otherwise, so the greedy path ends at mean 3.0 and the B path at 3.75.
        def generate_candidate(question, draft, p):
            name = p.chunk_id.upper()
            if not draft:
                return candidate(f"{name}1.", isuse=5 if name == "A" else 3, is_final=False)
            if draft.startswith("B1") and name == "B":
                return candidate("B2.")
            return candidate(f"{name}2.", issup="partially_supported", isuse=1)
        def build():
            model = make_model({}, passages=("a", "b"))
            model.generate_candidate = generate_candidate
            return model
        self.assertEqual(build().answer("q"), "A1. [a] A2. [a]")
        self.assertEqual(build().answer("q", beam_size=2), "B1. [b] B2. [b]")

    def test_only_transient_api_errors_are_retried(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        rate_limit = openai.RateLimitError("slow down", response=httpx.Response(429, request=request), body=None)
        bad_request = openai.BadRequestError(
            "invalid: rate limit of 500 exceeded timeout", response=httpx.Response(400, request=request), body=None)

        def client_raising(errors):
            calls = []
            def parse(**kw):
                calls.append(kw)
                if errors:
                    raise errors.pop(0)
                return SimpleNamespace(output_parsed="ok")
            return SimpleNamespace(responses=SimpleNamespace(parse=parse)), calls

        client, calls = client_raising([rate_limit, openai.APIConnectionError(request=request)])
        model = rag.SelfRAG(client, None, model="test", retry_base_delay=0)
        self.assertEqual(model._parse_with_retries(messages=[], text_format=rag.NoCtxStep), "ok")
        self.assertEqual(len(calls), 3)

        # A 400 whose message happens to contain "rate", "500" and "timeout" is not retried.
        for error in (bad_request, ValueError("rate 429")):
            client, calls = client_raising([error])
            model = rag.SelfRAG(client, None, model="test", retry_base_delay=0)
            with self.assertRaises(type(error)):
                model._parse_with_retries(messages=[], text_format=rag.NoCtxStep)
            self.assertEqual(len(calls), 1)

        client, calls = client_raising([rate_limit] * 5)
        model = rag.SelfRAG(client, None, model="test", max_retries=2, retry_base_delay=0)
        with self.assertRaises(openai.RateLimitError):
            model._parse_with_retries(messages=[], text_format=rag.NoCtxStep)
        self.assertEqual(len(calls), 3)

    def test_missing_parsed_output_is_explicit_error(self):
        client = SimpleNamespace(responses=SimpleNamespace(parse=lambda **kw: SimpleNamespace(output_parsed=None)))
        model = rag.SelfRAG(client, None, model="test")
        with self.assertRaisesRegex(ValueError, "no parsed output"):
            model._parse_with_retries(messages=[], text_format=rag.NoCtxStep)


class KnowledgeBaseTests(unittest.TestCase):
    def test_chunks_overlap_and_cover_the_text(self):
        text = "abcdefghij" * 3
        chunks = kb_index.chunk_text(text, size_chars=12, overlap_chars=4)
        self.assertEqual(chunks[0], text[:12])
        self.assertEqual(chunks[1], text[8:20])
        self.assertTrue(all(len(c) <= 12 for c in chunks))
        self.assertTrue(chunks[-1].endswith(text[-4:]))
        self.assertEqual(kb_index.chunk_text("a  b\n\nc", 100, 0), ["a b c"])
        self.assertEqual(kb_index.chunk_text("   ", 10, 2), [])
        self.assertEqual(kb_index.chunk_text("abcdef", 3, 0), ["abc", "def"])

    def test_overlap_that_cannot_advance_is_rejected_instead_of_looping(self):
        for size, overlap in [(10, 10), (10, 11), (10, -1), (0, 0)]:
            with self.assertRaises(ValueError):
                kb_index.chunk_text("some text to split", size, overlap)

    def test_metadata_round_trips_through_json(self):
        meta = kb_index.Meta(embed_model="m", embed_dimensions=None, chunks=[
            kb_index.Chunk(vec_id=0, chunk_id="a.md:0", source="kb/a.md", text="caf\u00e9 text")])
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "meta.json"
            kb_index.save_meta(meta, path)
            self.assertEqual(kb_index.load_meta(path), meta)
            self.assertTrue(path.read_text(encoding="utf-8").lstrip().startswith("{"))

    def test_cli_rejects_bad_overlap_before_any_api_call(self):
        main = load("main", stubs=("faiss", "numpy"))
        args = SimpleNamespace(chunk_chars=100, overlap_chars=100)
        with patch.object(main, "make_client", side_effect=AssertionError("client created")):
            with self.assertRaisesRegex(SystemExit, "overlap-chars"):
                main.cmd_ingest(args)


if __name__ == "__main__":
    unittest.main()
