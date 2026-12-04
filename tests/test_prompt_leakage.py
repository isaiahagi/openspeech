import unittest

from scripts.check_prompt_leakage import overlaps, words


class PromptLeakageTests(unittest.TestCase):
    def test_reports_exact_match_even_below_ngram_length(self):
        result = overlaps([{"id": "short", "text": "Light snow."}], [words("Light snow")], 6)
        self.assertEqual(result, {"short": {"exact": True, "shared_ngrams": []}})

    def test_reports_shared_phrase_without_claiming_exact_match(self):
        result = overlaps([{"id": "different", "text": "Over the lane it fell."}],
                          [words("Down the lane it rolled.")], 3)
        self.assertEqual(result, {"different": {"exact": False, "shared_ngrams": ["the lane it"]}})

    def test_rejects_nonpositive_ngram_length(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            overlaps([], [], 0)
