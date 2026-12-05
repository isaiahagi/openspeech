import unittest

import numpy as np

from openspeech.data.ctc import forced_path, phone_error_rate, phone_intervals


class ErrorRateTests(unittest.TestCase):
    def test_counts_substitutions_insertions_and_deletions(self):
        self.assertEqual(phone_error_rate([1, 2, 3], [1, 2, 3]), 0)
        self.assertAlmostEqual(phone_error_rate([1, 2, 3], [1, 9, 3]), 1 / 3)
        self.assertEqual(phone_error_rate([1], [2, 3, 4]), 3)
        self.assertEqual(phone_error_rate([1, 2], []), 1)

    def test_empty_reference_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "reference"):
            phone_error_rate([], [1])


if __name__ == "__main__":
    unittest.main()
