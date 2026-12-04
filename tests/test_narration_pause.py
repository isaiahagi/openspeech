import unittest
from pathlib import Path

from benchmarks.common import load_prompts
from openspeech.tokenizer import SILENCE, Vocabulary
from openspeech.tokenizer.narration_pause import narration_pause_ids


class NarrationPauseTests(unittest.TestCase):
    def setUp(self):
        self.text = "one two three four five six seven eight nine ten, one two three four five six seven eight nine ten."
        self.vocabulary = Vocabulary(["<pad>", SILENCE, "ɛ", "ɹ", "z"])

    def test_questions_are_skipped_before_phonemization(self):
        def no_phonemization(_):
            self.fail("Question should be bypassed")

        self.assertIsNone(narration_pause_ids(self.text[:-1] + "?", no_phonemization, self.vocabulary, 20))
        questions = [item for item in load_prompts(Path("configs/kokoro_challenge.json"), ["dev"])
                     if item["category"] == "question"]
        self.assertEqual([item["id"] for item in questions], ["ab-02", "ab-03"])
        for item in questions:
            with self.subTest(prompt=item["id"]):
                self.assertIsNone(narration_pause_ids(item["text"], no_phonemization, self.vocabulary, 20))

    def test_inserts_only_a_token_safe_break_within_length_budget(self):
        def phonemize(text):
            return {self.text: ["ɛ", "ɹ", "z"], self.text.split(", ")[0] + ",": ["ɛɹ"],
                    self.text.split(", ")[1]: ["z"]}[text]

        self.assertEqual(narration_pause_ids(self.text, phonemize, self.vocabulary, 6), [1, 2, 3, 1, 4, 1])
        self.assertIsNone(narration_pause_ids(self.text, phonemize, self.vocabulary, 5))

    def test_rejects_a_real_pronunciation_change_even_when_text_is_eligible(self):
        def phonemize(text):
            return {self.text: ["ɛ", "ɹ", "z"], self.text.split(", ")[0] + ",": ["ɛɹ"],
                    self.text.split(", ")[1]: ["ɹ"]}[text]

        self.assertIsNone(narration_pause_ids(self.text, phonemize, self.vocabulary, 20))
