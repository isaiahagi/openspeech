import unittest

from openspeech.tokenizer.normalize import expand_text


class CurrencyExpansionTests(unittest.TestCase):
    def test_scale_words_come_before_the_currency(self):
        self.assertEqual(expand_text("It cost $5 million."), "It cost 5 million dollars.")
        self.assertEqual(expand_text("Over $3.5 billion was spent"), "Over 3.5 billion dollars was spent")
        self.assertEqual(expand_text("$1,200 thousand"), "1,200 thousand dollars")


if __name__ == "__main__":
    unittest.main()
