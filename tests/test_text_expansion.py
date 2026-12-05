import unittest

from openspeech.tokenizer.normalize import expand_text, two_digit, year_words


class CurrencyExpansionTests(unittest.TestCase):
    def test_scale_words_come_before_the_currency(self):
        self.assertEqual(expand_text("It cost $5 million."), "It cost 5 million dollars.")
        self.assertEqual(expand_text("Over $3.5 billion was spent"), "Over 3.5 billion dollars was spent")
        self.assertEqual(expand_text("$1,200 thousand"), "1,200 thousand dollars")

    def test_longer_decimals_are_left_intact(self):
        for text in ("Fuel is $1.999 today", "A rate of $12.3456", "$1,000.125 exactly"):
            self.assertEqual(expand_text(text), text)

    def test_ordinary_amounts_still_expand(self):
        self.assertEqual(expand_text("Pay $1,000, then $12.50."), "Pay 1,000 dollars, then 12 dollars and 50 cents.")
        self.assertEqual(expand_text("Only $0.01"), "Only 1 cent")


class PhoneNumberTests(unittest.TestCase):
    def test_ten_digit_numbers_are_spelled_completely(self):
        spoken = "five five five, one two three, four five six seven"
        self.assertEqual(expand_text("Call 555-123-4567 now"), f"Call {spoken} now")
        self.assertEqual(expand_text("Call (555) 123-4567 now"), f"Call {spoken} now")
        self.assertEqual(expand_text("Call 1-555-123-4567."), f"Call one, {spoken}.")

    def test_seven_digit_numbers_are_unchanged_in_behavior(self):
        self.assertEqual(expand_text("Dial 867-5309"), "Dial eight six seven, five three zero nine")


class YearBoundaryTests(unittest.TestCase):
    def test_century_and_decade_readings(self):
        for year, words in ((1100, "eleven hundred"), (1900, "nineteen hundred"), (2009, "two thousand nine"),
                            (2010, "twenty ten"), (2099, "twenty ninety-nine")):
            with self.subTest(year=year):
                self.assertEqual(year_words(year), words)

    def test_values_outside_the_supported_range_are_rejected(self):
        for year in (1099, 2100):
            with self.assertRaises(ValueError):
                year_words(year)
        for value in (-1, 100):
            with self.assertRaises(ValueError):
                two_digit(value)


if __name__ == "__main__":
    unittest.main()
