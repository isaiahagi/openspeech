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

class ForcedPathTests(unittest.TestCase):
    def emissions(self, winners: list[int]) -> np.ndarray:
        scores = np.full((len(winners), 3), -10.0, dtype=np.float32)
        scores[np.arange(len(winners)), winners] = 0.0
        return scores

    def test_repeated_phones_need_a_blank_between_them(self):
        path = forced_path(self.emissions([1, 0, 1]), [1, 1], blank=0)
        self.assertEqual(path.tolist(), [1, 2, 3])
        with self.assertRaisesRegex(ValueError, "cannot contain"):
            forced_path(self.emissions([1, 1]), [1, 1], blank=0)

    def test_invalid_targets_and_emissions_are_rejected(self):
        nan = self.emissions([1, 2])
        nan[0, 0] = np.nan
        for scores, target in ((self.emissions([1]), []), (self.emissions([1]), [0]), (nan, [1])):
            with self.assertRaises(ValueError):
                forced_path(scores, target, blank=0)


class PhoneIntervalTests(unittest.TestCase):
    def test_sustained_quiet_blanks_become_silence_between_phones(self):
        path = np.array([1, 1, 2, 2, 2, 2, 2, 3, 3])
        quiet = np.array([False, False, True, True, True, True, True, False, False])
        intervals = phone_intervals(path, ["a", "b"], quiet, duration=0.2)
        self.assertEqual([label for _, _, label in intervals], ["a", "sil", "b"])
        self.assertEqual((intervals[0][0], intervals[-1][1]), (0.0, 0.2))
        for (_, end, _), (start, _, _) in zip(intervals, intervals[1:]):
            self.assertEqual(end, start)

    def test_a_skipped_phone_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "every phone"):
            phone_intervals(np.array([1, 1]), ["a", "b"], np.array([False, False]), 0.1)


if __name__ == "__main__":
    unittest.main()
