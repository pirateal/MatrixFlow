import io
import json
import tempfile
import unittest
from pathlib import Path

from ai_inference.stream_sentiment import analyze_file, iter_sentences, score_sentence


class StreamingSentimentTests(unittest.TestCase):
    def test_sentence_boundaries_across_chunks(self):
        self.assertEqual(
            list(iter_sentences(io.StringIO("Good work. Bad result! Fine?"), chunk_chars=5)),
            ["Good work.", "Bad result!", "Fine?"],
        )

    def test_bounded_fragments_for_unbroken_input(self):
        fragments = list(iter_sentences(io.StringIO("x" * 31), chunk_chars=4,
                                        max_sentence_chars=7))
        self.assertEqual([len(part) for part in fragments], [7, 7, 7, 7, 3])
        self.assertEqual("".join(fragments), "x" * 31)

    def test_deterministic_lexicon_scores(self):
        self.assertEqual(score_sentence("Great and useful! Good."),
                         {"sentence": "Great and useful! Good.", "label": "positive",
                          "positive_hits": 3, "negative_hits": 0,
                          "matched_words": 3, "word_count": 4})
        self.assertEqual(score_sentence("An ordinary statement."),
                         {"sentence": "An ordinary statement.", "label": "neutral",
                          "positive_hits": 0, "negative_hits": 0,
                          "matched_words": 0, "word_count": 3})

    def test_file_to_jsonl_and_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.txt"
            path.write_text("Good result. Broken and slow.", encoding="utf-8")
            output = io.StringIO()
            count = analyze_file(path, output, chunk_chars=6)
            rows = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(count, 2)
            self.assertEqual([row["label"] for row in rows], ["positive", "negative"])

    def test_invalid_limits_rejected(self):
        with self.assertRaises(ValueError):
            list(iter_sentences(io.StringIO("text"), chunk_chars=0))


if __name__ == "__main__":
    unittest.main()
