import unittest

from benchmarks.common import safe_label, validate_prompt_ids


class BenchmarkLabelTests(unittest.TestCase):
    def test_label_stays_inside_benchmark(self):
        self.assertEqual(safe_label("openspeech-b6.000"), "openspeech-b6.000")
        for label in ("", "..", "../outside", "one/two", "one\\two", "C:audio", "x.", "NUL.wav"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                safe_label(label)

    def test_case_insensitive_prompt_collisions(self):
        with self.assertRaisesRegex(ValueError, "Duplicate prompt"):
            validate_prompt_ids([{"id": "Dev-01"}, {"id": "dev-01"}])
