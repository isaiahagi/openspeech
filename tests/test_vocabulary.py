import unittest

from openspeech.tokenizer import PAD, SILENCE, Vocabulary, normalize_text


class NormalizeTextTests(unittest.TestCase):
    def test_typographic_punctuation_and_whitespace_are_unified(self):
        self.assertEqual(normalize_text("  \u201cIt\u2019s\u201d \u2014 fine\u2013really\n\tnow  "),
                         '"It\'s" fine really now')
        self.assertEqual(normalize_text("\uff28\uff49\u2026"), "Hi...")  # NFKC folds full-width forms


class VocabularyTests(unittest.TestCase):
    def test_encodes_in_order(self):
        self.assertEqual(Vocabulary([PAD, SILENCE, "a", "b"]).encode(["b", SILENCE, "a"]), [3, 1, 2])

    def test_all_unknown_phones_are_listed_once(self):
        with self.assertRaisesRegex(ValueError, "x, y$"):
            Vocabulary([PAD, SILENCE]).encode(["y", "x", "y"])

    def test_reserved_symbols_must_lead_and_be_unique(self):
        for symbols in ([SILENCE, PAD], [PAD, "a"], [PAD, SILENCE, "a", "a"], []):
            with self.subTest(symbols=symbols), self.assertRaises(ValueError):
                Vocabulary(symbols)


if __name__ == "__main__":
    unittest.main()
