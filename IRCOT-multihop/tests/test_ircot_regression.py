"""Offline checks of the IRCoT loop, answer parsing, scoring and the eval split.

The model and retriever are stubbed; no API key or retrieval dependency is needed.
"""
import contextlib
import importlib.util
import io
import pathlib
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ircot_under_test", ROOT / "main.py")
ircot = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ircot
spec.loader.exec_module(ircot)


def node(title, text="text"):
    return SimpleNamespace(node=SimpleNamespace(
        node_id=title, metadata={"file_name": title}, get_content=lambda **kw: text))


class FakeRetriever:
    """Returns the scripted titles for each query, in order, and records the queries."""
    def __init__(self, *results):
        self.similarity_top_k = 2
        self.queries = []
        self._results = iter(results)

    def retrieve(self, query):
        self.queries.append(query)
        return [node(title) for title in next(self._results)]


def run(replies, retriever, **kwargs):
    """Run ircot_answer with scripted model replies; return (answer, prompts, printed trace)."""
    prompts, replies, out = [], iter(replies), io.StringIO()
    def fake_llm(client, model, prompt, temp, max_tokens):
        prompts.append(prompt)
        return next(replies)
    with patch.object(ircot, "llm", fake_llm), contextlib.redirect_stdout(out):
        answer = ircot.ircot_answer("Q?", retriever, [], None, "m", K=2, **kwargs)
    return answer, prompts, out.getvalue()


class LoopTests(unittest.TestCase):
    def test_each_cot_sentence_drives_a_retrieval_and_the_reader_answers(self):
        retriever = FakeRetriever(["a.txt", "b.txt"], ["a.txt", "c.txt"])
        answer, prompts, _ = run(
            ["The prize went to Curie. Extra sentence dropped.", "So the answer is: Paris.",
             "The prize went to Curie. Curie died in Paris. So the answer is: Paris."], retriever)
        # Step 2 stops the loop, so only the question and step 1 are used as queries.
        self.assertEqual(retriever.queries, ["Q?", "The prize went to Curie."])
        self.assertEqual(len(prompts), 3)
        self.assertTrue(prompts[1].endswith("Q: Q?\nA: The prize went to Curie.\n"))
        # The reader sees every collected paragraph (including the second-hop one) and no CoT prefix.
        self.assertIn("Wikipedia Title: c.txt", prompts[2])
        self.assertTrue(prompts[2].endswith("Q: Q?\nA:"))
        self.assertEqual(answer, "Paris")

    def test_reader_runs_even_when_the_loop_reached_an_answer(self):
        answer, prompts, _ = run(["So the answer is: loop.", "So the answer is: reader."], FakeRetriever(["a.txt"]))
        self.assertEqual((answer, len(prompts)), ("reader", 2))

    def test_repeated_sentence_stops_the_loop(self):
        retriever = FakeRetriever(["a.txt"], ["b.txt"])
        answer, prompts, trace = run(["Same step.", "Same step.", "So the answer is: Z."], retriever, trace=True)
        self.assertEqual(retriever.queries, ["Q?", "Same step."])
        self.assertEqual((answer, len(prompts)), ("Z", 3))
        self.assertIn("reasoning step repeated", trace)

    def test_max_steps_bounds_the_loop(self):
        retriever = FakeRetriever(*[["a.txt"]] * 3)
        _, prompts, trace = run(["One.", "Two.", "The answer is: Z."], retriever, max_steps=2, trace=True)
        self.assertEqual(len(prompts), 3)
        self.assertIn("max_steps=2 reached", trace)

    def test_trace_shows_titles_new_paragraphs_steps_and_stop_reason(self):
        retriever = FakeRetriever(["a.txt", "b.txt"], ["a.txt", "c.txt"])
        answer, _, trace = run(["Hop one.", "So the answer is: Y.", "Hop one. So the answer is: Y."],
                               retriever, trace=True)
        lines = trace.splitlines()
        self.assertEqual(lines[0], "[retrieve]  a.txt, b.txt -> new: a.txt, b.txt")
        self.assertEqual(lines[1], "[reason 1]  Hop one.")
        self.assertEqual(lines[2], "[retrieve]  a.txt, c.txt -> new: c.txt")
        self.assertEqual(lines[3], "[reason 2]  So the answer is: Y.")
        self.assertEqual(lines[4], '[stop]      reasoning step contains "answer is"; 3 paragraphs collected in 2 steps')
        self.assertTrue(lines[5].startswith("[reader]"))
        self.assertTrue(all(len(line) <= 100 for line in lines))

    def test_no_trace_output_by_default(self):
        self.assertEqual(run(["The answer is: Y.", "The answer is: Y."], FakeRetriever(["a.txt"]))[2], "")


class ParsingAndScoringTests(unittest.TestCase):
    def test_first_sentence_keeps_abbreviations_and_initials_together(self):
        for text, expected in [
            ("He moved to St. Louis in 1900. Then left.", "He moved to St. Louis in 1900."),
            ("Wings was directed by William A. Wellman. More.", "Wings was directed by William A. Wellman."),
            ("It is 3.5 km long. More.", "It is 3.5 km long."),
            ("Is it so? Yes.", "Is it so?"),
            ("No terminator", "No terminator"),
        ]:
            self.assertEqual(ircot.first_sentence(text), expected)

    def test_extract_answer_handles_missing_colon_period_and_abbreviations(self):
        for text, expected in [
            ("So the answer is: Danube.", "Danube"),
            ("So the answer is Danube.", "Danube"),
            ("X was born in Ulm. So the answer is: St. Louis.", "St. Louis"),
            ("So the answer is: William A. Wellman.", "William A. Wellman"),
            ("The answer is: X-rays. Trailing chatter.", "X-rays"),
            ("ANSWER IS:   Ulm Minster", "Ulm Minster"),
            ("no marker here", "no marker here"),
        ]:
            self.assertEqual(ircot.extract_answer(text), expected)

    def test_f1_gives_partial_credit_where_em_gives_none(self):
        self.assertEqual((ircot.em("Danube River", "Danube"), ircot.em("the Danube.", "Danube")), (0, 1))
        self.assertAlmostEqual(ircot.f1("Danube River", "Danube"), 2 / 3)
        self.assertEqual(ircot.f1("the Danube.", "Danube"), 1.0)
        self.assertEqual(ircot.f1("Rhine", "Danube"), 0.0)
        self.assertEqual(ircot.f1("", "Danube"), 0.0)


class DemoBuildTests(unittest.TestCase):
    def test_bundled_demos_are_multi_hop_with_multi_sentence_cots(self):
        examples = ircot.read_jsonl(str(ROOT / "demos_source.jsonl"))
        self.assertGreaterEqual(len(examples), 3)
        for ex in examples:
            self.assertGreaterEqual(len(ex["gold_docs"]), 2)
            self.assertGreaterEqual(len(ex["distractor_docs"]), 3)
            steps = []
            rest = ex["cot"]
            while rest:
                steps.append(ircot.first_sentence(rest))
                rest = rest[len(steps[-1]):].strip()
            self.assertGreaterEqual(len(steps), 3)
            self.assertIn("answer is", steps[-1])

    def test_committed_demo_sets_match_build_demos_output(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            ircot.build_demo_sets(str(ROOT / "demos_source.jsonl"), tmp, 3, [1, 2, 3], [0, 1, 2])
            built = sorted(pathlib.Path(tmp).glob("*.json"))
            self.assertEqual(len(built), 9)
            for path in built:
                self.assertEqual(ircot.load_json(str(path)), ircot.load_json(str(ROOT / "demos" / path.name)))

    def test_warns_when_n_demos_exceeds_available_examples(self):
        import tempfile
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out):
            ircot.build_demo_sets(str(ROOT / "demos_source.jsonl"), tmp, 99, [1], [0])
            self.assertEqual(len(ircot.load_json(str(pathlib.Path(tmp) / "demos_M1_seed0.json"))), 5)
        self.assertIn("warning: n_demos=99", out.getvalue())


class SplitTests(unittest.TestCase):
    def test_bundled_dev_set_does_not_leak_into_any_demo(self):
        dev = ircot.read_jsonl(str(ROOT / "dev.jsonl"))
        corpus = {path.name: ircot.norm(path.read_text(encoding="utf-8")) for path in (ROOT / "data").glob("*.txt")}
        demo_paths = sorted((ROOT / "demos").glob("*.json"))
        self.assertEqual(len(demo_paths), 9)
        for path in demo_paths:
            demos = ircot.load_json(str(path))
            ircot.validate_eval_split(dev, demos)
            for demo in demos:
                for doc in demo["docs"]:
                    # No demo paragraph is lifted from the retrieval corpus.
                    self.assertFalse(any(ircot.norm(doc["text"]) in text for text in corpus.values()), doc["title"])
        for row in dev:
            self.assertGreaterEqual(len(row["supporting_documents"]), 2)
            for filename in row["supporting_documents"]:
                self.assertTrue((ROOT / "data" / filename).is_file())
                # Supporting documents really contain the answer somewhere among them.
            self.assertTrue(any(ircot.norm(row["answer"]) in corpus[name] for name in row["supporting_documents"]))

    def test_dev_answer_inside_a_demo_paragraph_or_cot_is_rejected(self):
        dev = [{"question": "Which river?", "answer": "Danube"}]
        leaky_doc = [{"question": "Other?", "cot": "c", "docs": [{"title": "Ulm", "text": "Ulm lies on the Danube."}]}]
        leaky_cot = [{"question": "Other?", "cot": "So the answer is: the Danube.", "docs": []}]
        clean = [{"question": "Other?", "cot": "c", "docs": [{"title": "Ulm", "text": "A Danubean city."}]}]
        for demos in (leaky_doc, leaky_cot):
            with self.assertRaisesRegex(ValueError, "answer appears in a demo"):
                ircot.validate_eval_split(dev, demos)
        ircot.validate_eval_split(dev, clean)

    def test_dev_supporting_document_used_as_a_demo_paragraph_is_rejected(self):
        dev = [{"question": "Which river?", "answer": "Danube", "supporting_documents": ["wikipedia_ulm.txt"]}]
        demos = [{"question": "Other?", "cot": "c", "docs": [{"title": "wikipedia_ulm.txt", "text": "A city."}]}]
        with self.assertRaisesRegex(ValueError, "supporting document used in a demo"):
            ircot.validate_eval_split(dev, demos)

    def test_overlap_rejected_after_normalization(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            ircot.validate_eval_split(
                [{"question": "Where is the city?"}], [{"question": "WHERE is city!"}]
            )

    def test_empty_and_duplicate_evaluation_rejected(self):
        for rows in ([], [{"question": "?"}], [{"question": "X"}, {"question": "x"}]):
            with self.assertRaises(ValueError):
                ircot.validate_eval_split(rows, [])

    def test_tuning_rejects_overlap_before_client_creation(self):
        with patch.object(ircot, "read_jsonl", return_value=[{"question": "same"}]), \
             patch.object(ircot, "load_json", return_value=[{"question": "Same?"}]), \
             patch.object(ircot, "OpenAI") as client:
            with self.assertRaisesRegex(ValueError, "overlap"):
                ircot.tune_km("unused", "unused", "unused", "unused", 5)
            client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
