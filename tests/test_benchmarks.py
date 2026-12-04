import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from benchmarks.common import SynthesisRecorder, safe_label, validate_prompt_ids


class BenchmarkLabelTests(unittest.TestCase):
    def test_label_stays_inside_benchmark(self):
        self.assertEqual(safe_label("openspeech-b6.000"), "openspeech-b6.000")
        for label in ("", "..", "../outside", "one/two", "one\\two", "C:audio", "x.", "NUL.wav"):
            with self.subTest(label=label), self.assertRaises(ValueError):
                safe_label(label)

    def test_case_insensitive_prompt_collisions(self):
        with self.assertRaisesRegex(ValueError, "Duplicate prompt"):
            validate_prompt_ids([{"id": "Dev-01"}, {"id": "dev-01"}])


class RecorderTests(unittest.TestCase):
    def test_raw_wave_preserves_overshoot(self):
        prompt = {"id": "dev-01", "text": "Sample", "set": "dev", "category": "short"}
        with TemporaryDirectory() as work:
            recorder = SynthesisRecorder(Path(work), "test", {})
            with self.assertRaisesRegex(ValueError, "invalid audio"):
                recorder.add(prompt, np.ones((10, 2)), 22050, 0.1)
            wave = np.array([-1.25, 0, 1.1], dtype=np.float32)
            recorder.add(prompt, wave, 22050, 0.1)
            restored, _ = sf.read(recorder.root / "raw/dev-01.wav", dtype="float32")
            np.testing.assert_array_equal(restored, wave)
