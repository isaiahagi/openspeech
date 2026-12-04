import unittest

import numpy as np

from openspeech.tokenizer import SILENCE
from scripts.diagnose_phrase_boundary import boundary_frames, local_quiet_ms


class PhraseDiagnosticTests(unittest.TestCase):
    def test_tracks_frames_at_the_same_spoken_boundary_with_and_without_silence(self):
        baseline = boundary_frames([SILENCE, "ɹ", "ɐ", SILENCE], [5, 8, 3, 4], 1)
        probe = boundary_frames([SILENCE, "ɹ", SILENCE, "ɐ", SILENCE], [5, 8, 7, 3, 4], 1)
        self.assertEqual((baseline["boundary_start_frame"], baseline["boundary_end_frame"]), (13, 13))
        self.assertEqual((probe["boundary_start_frame"], probe["boundary_end_frame"]), (13, 20))
        self.assertEqual(probe["silence_token_frames"], 7)
        self.assertEqual((probe["left_phone"], probe["right_phone"]), ("ɹ", "ɐ"))
        with self.assertRaisesRegex(ValueError, "internal"):
            boundary_frames([SILENCE, "ɹ", "ɐ"], [5, 8, 3], 2)

    def test_detects_local_quiet_run_without_counting_distant_silence(self):
        wave = np.full(1000, 0.3, dtype=np.float32)
        wave[:100] = 0
        wave[480:525] = 0
        self.assertEqual(local_quiet_ms(wave, center=500, rate=1000), 45)
        self.assertEqual(local_quiet_ms(wave, center=700, rate=1000), 0)
