"""Sentence probability alignment and retrieval control without model calls."""
import contextlib
import importlib.util
import io
import pathlib
import sys
import unittest
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("flare_under_test", ROOT / "main.py")
flare = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = flare
spec.loader.exec_module(flare)


class ConfidenceTests(unittest.TestCase):
    def make_client(self, responses):
        calls = []
        replies = iter(responses)
        def create(**kwargs):
            calls.append(kwargs)
            text, finish_reason = next(replies)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=text), finish_reason=finish_reason, logprobs=None)])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls

    def test_token_limited_fragment_is_retried_before_finalization(self):
        client, calls = self.make_client([("Quantum computing uses", "length"),
                                          ("Quantum computing uses qubits.", "stop")])
        model = flare.FLARE(client, SimpleNamespace(similarity_top_k=1))
        text, _, finished = model._call_llm("Question", max_tokens=50)
        self.assertEqual(text, "Quantum computing uses qubits.")
        self.assertTrue(finished)
        self.assertGreater(calls[1]["max_tokens"], calls[0]["max_tokens"])

    def test_complete_first_sentence_does_not_retry_a_discarded_tail(self):
        client, calls = self.make_client([("Known fact. Later unfinished", "length")])
        model = flare.FLARE(client, SimpleNamespace(similarity_top_k=1))
        text, _, finished = model._call_llm("Question", max_tokens=50)
        self.assertFalse(finished)
        self.assertEqual(len(calls), 1)
        self.assertEqual(flare.sentence_confidence(text, None, .4)[0], "Known fact.")

    def test_repeated_truncation_returns_the_fragment_unpunctuated(self):
        client, calls = self.make_client([("Still incomplete", "length"), ("Still incomplete", "length")])
        model = flare.FLARE(client, SimpleNamespace(similarity_top_k=1))
        text, _, finished = model._call_llm("Question", max_tokens=50)
        self.assertEqual((text, finished), ("Still incomplete", False))
        self.assertEqual(len(calls), 2)

    def test_abbreviation_is_not_retried_as_a_complete_sentence(self):
        client, calls = self.make_client([("It was built by Dr.", "length"),
                                          ("It was built by Dr. Chen.", "stop")])
        model = flare.FLARE(client, SimpleNamespace(similarity_top_k=1))
        self.assertEqual(model._call_llm("Question", max_tokens=50)[0], "It was built by Dr. Chen.")
        self.assertEqual(len(calls), 2)

    def test_later_uncertain_sentence_does_not_trigger_retrieval(self):
        sentence, confidence, query = flare.sentence_confidence(
            "Known fact. Guess later.", [(b"Known fact.", .9), (b" Guess later.", .01)], .4
        )
        self.assertEqual((sentence, confidence, query), ("Known fact.", .9, "Known fact."))

    def test_uncertain_tokens_removed_from_query(self):
        sentence, confidence, query = flare.sentence_confidence(
            "Born in Paris.", [(b"Born in", .9), (b" Paris", .1), (b".", .9)], .4
        )
        self.assertEqual(confidence, .1)
        self.assertNotIn("Paris", query)

    def test_unicode_bytes_and_cross_sentence_token(self):
        raw = "Café. Later.".encode()
        tokens = [(raw[:4], .9), (raw[4:6], .8), (raw[6:], .7)]
        self.assertEqual(flare.sentence_confidence("Café. Later.", tokens, .4),
                         ("Café.", .8, "Café."))

    def test_misalignment_has_no_confidence(self):
        self.assertIsNone(flare.sentence_confidence("Fact.", [(b"Other", .9)], .4)[1])

    def test_missing_probabilities_retrieve_and_regenerate(self):
        model = flare.FLARE(None, SimpleNamespace(similarity_top_k=1), max_steps=1)
        replies = iter([("Draft.", None, True), ("Grounded.", None, True)])
        model._call_llm = lambda *args, **kwargs: next(replies)
        queries = []
        model._retrieve_documents = lambda q: queries.append(q) or [("kb.txt", "Evidence")]
        self.assertEqual(model.generate("Question?", initial_context=""), "Grounded.")
        self.assertEqual(queries, ["Draft."])

    def test_uncertainty_only_in_later_sentence_makes_no_retrieval(self):
        model = flare.FLARE(None, SimpleNamespace(similarity_top_k=1), max_steps=1)
        model._call_llm = lambda *a, **kw: ("Known. Guess.", [(b"Known.", .9), (b" Guess.", .01)], True)
        model._retrieve_documents = lambda q: self.fail("Unexpected retrieval")
        self.assertEqual(model.generate("Question?", initial_context=""), "Known.")


def confident(text, finished=False):
    """A draft reply whose tokens are all high-probability, so no retrieval triggers."""
    return text, [(text.encode(), .9)], finished


class SentenceBoundaryTests(unittest.TestCase):
    def test_abbreviations_initials_and_list_numbers_do_not_end_a_sentence(self):
        for text, expected in [
            ("Dr. Smith led the work. More.", "Dr. Smith led the work."),
            ("1. Qubits use superposition. 2. Next.", "1. Qubits use superposition."),
            ("J. K. Rowling wrote it. More.", "J. K. Rowling wrote it."),
            ("It uses e.g. qubits. More.", "It uses e.g. qubits."),
            ("Bitcoin launched in 2009. More.", "Bitcoin launched in 2009."),
            ("Pi is 3.14 roughly. More.", "Pi is 3.14 roughly."),
            ("Is it fast? Yes.", "Is it fast?"),
        ]:
            self.assertEqual(flare.sentence_confidence(text, None, .4)[0], expected)

    def test_no_terminator_is_reported(self):
        self.assertIsNone(flare.first_sentence_end("no terminator here"))
        self.assertIsNone(flare.first_sentence_end("Built by Dr."))


class LoopTests(unittest.TestCase):
    def make_model(self, replies, max_steps=10):
        model = flare.FLARE(None, SimpleNamespace(similarity_top_k=1), max_steps=max_steps)
        replies = iter(replies)
        model._call_llm = lambda *a, **kw: next(replies)
        model._retrieve_documents = lambda q: self.fail("Unexpected retrieval")
        return model

    def test_generates_past_two_sentences_until_the_model_finishes(self):
        model = self.make_model([confident("One. Two."), confident("Two. Three."),
                                 confident("Three. Four."), confident("Four.", finished=True)])
        self.assertEqual(model.generate("Q?", initial_context=""), "One. Two. Three. Four.")

    def test_decimal_and_abbreviation_do_not_end_generation_early(self):
        model = self.make_model([confident("Dr. Chen measured 3.5 units. Next."),
                                 confident("It was U.S. made.", finished=True)])
        self.assertEqual(model.generate("Q?", initial_context=""),
                         "Dr. Chen measured 3.5 units. It was U.S. made.")

    def test_empty_continuation_stops(self):
        model = self.make_model([confident("One. Two."), ("", None, True)])
        self.assertEqual(model.generate("Q?", initial_context=""), "One.")

    def test_done_marker_stops_and_is_not_part_of_the_answer(self):
        model = self.make_model([confident("One. Two."), confident(flare.DONE, finished=True)])
        self.assertEqual(model.generate("Q?", initial_context=""), "One.")

    def test_continuation_prompt_carries_the_answer_so_far_and_the_marker(self):
        prompts = []
        model = self.make_model([confident("One. Two."), confident("Two.", finished=True)])
        call = model._call_llm
        model._call_llm = lambda prompt, **kw: prompts.append(prompt) or call()
        model.generate("Q?", initial_context="")
        self.assertNotIn(flare.DONE, prompts[0])
        self.assertIn("Answer: One.", prompts[1])
        self.assertIn(flare.DONE, prompts[1])

    def test_repeated_sentence_stops_without_being_appended(self):
        model = self.make_model([confident("One. Two."), confident("Two. Three."), confident("One. Two.")])
        self.assertEqual(model.generate("Q?", initial_context=""), "One. Two.")

    def test_max_steps_bounds_the_number_of_sentences(self):
        model = self.make_model([confident(f"S{i}. more") for i in range(10)], max_steps=3)
        self.assertEqual(model.generate("Q?", initial_context=""), "S0. S1. S2.")

    def test_unterminated_fragment_is_kept_instead_of_raising(self):
        model = self.make_model([confident("A very long clause without an end", finished=False),
                                 confident("Done.", finished=True)])
        self.assertEqual(model.generate("Q?", initial_context=""),
                         "A very long clause without an end Done.")

    def test_regenerated_sentence_keeps_its_terminator_and_abbreviation(self):
        model = flare.FLARE(None, SimpleNamespace(similarity_top_k=1))
        replies = iter([("Draft?", None, True), ("Was it St. Louis? Yes it was.", None, True)])
        model._call_llm = lambda *a, **kw: next(replies)
        model._retrieve_documents = lambda q: [("kb.txt", "Evidence")]
        self.assertEqual(model.generate("Q?", initial_context=""), "Was it St. Louis?")

    def test_on_step_reports_skip_and_retrieve_decisions(self):
        model = flare.FLARE(None, SimpleNamespace(similarity_top_k=1), theta=.4, beta=.4)
        replies = iter([confident("Known fact. More."),
                        ("Born in Paris.", [(b"Born in", .9), (b" Paris", .1), (b".", .9)], True),
                        ("Born in Lyon.", None, True)])
        model._call_llm = lambda *a, **kw: next(replies)
        model._retrieve_documents = lambda q: [("bio.txt", "Evidence")]
        steps = []
        self.assertEqual(model.generate("Q?", initial_context="", on_step=steps.append),
                         "Known fact. Born in Lyon.")
        self.assertEqual([(s["retrieve"], s["draft"], s["sentence"]) for s in steps],
                         [(False, "Known fact.", "Known fact."), (True, "Born in Paris.", "Born in Lyon.")])
        self.assertEqual((steps[1]["min_prob"], steps[1]["query"], steps[1]["sources"]),
                         (.1, "Born in .", ["bio.txt"]))


class ContextAndReportingTests(unittest.TestCase):
    def test_over_long_document_is_truncated_not_dropped(self):
        model = flare.FLARE(None, SimpleNamespace(similarity_top_k=1))
        context = model._format_context(["a" * 50, "b" * 50, "c" * 50], max_chars=80)
        self.assertIn("a" * 50, context)
        self.assertIn("[Document 2]\n" + "b" * 30, context)
        self.assertNotIn("b" * 31, context)
        self.assertNotIn("[Document 3]", context)
        self.assertTrue(model._format_context(["x" * 500], max_chars=100).endswith("x" * 100))

    def test_retriever_results_carry_source_names(self):
        node = SimpleNamespace(metadata={"file_name": "kb.txt"}, get_content=lambda **kw: "Body")
        retriever = SimpleNamespace(retrieve=lambda q: [SimpleNamespace(node=node)])
        model = flare.FLARE(None, retriever)
        self.assertEqual(model._retrieve_documents("query"), [("kb.txt", "Body")])
        self.assertEqual(model._retrieve_documents("  "), [])

    def test_token_f1(self):
        self.assertEqual(flare.token_f1("Qubits use superposition.", "qubits use superposition"), 1.0)
        self.assertEqual(flare.token_f1("unrelated words", "qubits"), 0.0)
        self.assertAlmostEqual(flare.token_f1("a b c d", "a b"), 2 * .5 * 1 / 1.5)

    def test_trace_output_shows_decision_query_sources_and_rewrite(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            flare.print_step({"step": 1, "draft": "Known.", "min_prob": .9, "retrieve": False,
                              "query": "", "sources": [], "sentence": "Known."}, theta=.4)
            flare.print_step({"step": 2, "draft": "Born in Paris.", "min_prob": .1, "retrieve": True,
                              "query": "Born in .", "sources": ["bio.txt"], "sentence": "Born in Lyon."}, theta=.4)
        text = out.getvalue()
        self.assertIn("min token prob 0.90 >= theta 0.40 -> SKIP", text)
        self.assertIn("min token prob 0.10 < theta 0.40 -> RETRIEVE", text)
        for expected in ("query:    Born in .", "sources:  bio.txt", "rewrite:  Born in Lyon."):
            self.assertIn(expected, text)
        self.assertTrue(all(len(line) <= 100 for line in text.splitlines()))


if __name__ == "__main__":
    unittest.main()
