import unittest

from openspeech.tokenizer import SILENCE, Vocabulary
from scripts.inference import prepare_input


class PhoneFallbackTests(unittest.TestCase):
    def test_supported_aliases_do_not_expand_known_symbols(self):
        vocab = Vocabulary(["<pad>", SILENCE, "t", "\u0259", "n", "a\u026a"])
        phonemize = lambda _: ["\u0294", "n\u0329", "a\u026a\u0259"]
        self.assertEqual(prepare_input("Words", phonemize, vocab, 7), [1, 2, 3, 4, 5, 3, 1])
        with self.assertRaisesRegex(ValueError, "phone limit"):
            prepare_input("Words", phonemize, vocab, 6)
        with self.assertRaisesRegex(ValueError, "missing"):
            prepare_input("Words", lambda _: ["\u0294", "a\u026a"], vocab, 7)
        exact = Vocabulary(["<pad>", SILENCE, "n\u0329", "\u0294", "a\u026a\u0259"])
        self.assertEqual(prepare_input("Words", phonemize, exact, 5), [1, 3, 2, 4, 1])
