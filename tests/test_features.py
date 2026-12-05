import unittest

import numpy as np

from openspeech.audio.features import FeatureExtractor
from openspeech.config import AudioConfig


class FeatureGridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = AudioConfig()
        cls.extractor = FeatureExtractor(cls.config)

    def test_every_feature_has_one_value_per_hop(self):
        rate, hop = self.config.sample_rate, self.config.hop_length
        wave = (0.5 * np.sin(2 * np.pi * 220 * np.arange(hop * 30 + 100) / rate)).astype(np.float32)
        features = self.extractor(wave)
        frames = len(wave) // hop
        self.assertEqual(features["mel"].shape, (frames, self.config.n_mels))
        for name in ("pitch", "voiced", "energy"):
            self.assertEqual(features[name].shape, (frames,))
        # A steady 220 Hz tone is voiced, and pitch is stored as log(f0 / 100 Hz).
        self.assertGreater(features["voiced"].mean(), 0.5)
        self.assertAlmostEqual(float(np.median(features["pitch"][features["voiced"]])), np.log(2.2), places=1)
        np.testing.assert_array_equal(features["mel"], self.extractor.mel(wave).numpy())

    def test_very_short_audio_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "too short"):
            self.extractor.mel(np.zeros(100, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
