import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from openspeech.audio.features import load_wave


class LoadWaveTests(unittest.TestCase):
    def test_corrupt_and_missing_files_raise_value_error(self):
        with tempfile.TemporaryDirectory() as folder:
            corrupt = Path(folder) / "broken.wav"
            corrupt.write_bytes(b"not a wave file")
            for path in (corrupt, Path(folder) / "missing.wav"):
                with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, path.name):
                    load_wave(path, 22050)

    def test_stereo_input_is_mixed_resampled_and_peak_normalized(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "stereo.wav"
            tone = np.sin(np.linspace(0, 200 * np.pi, 8000)) * 0.2
            sf.write(path, np.stack((tone, tone), axis=1), 16000, subtype="FLOAT")
            wave = load_wave(path, 22050)
        self.assertEqual((wave.ndim, wave.dtype), (1, np.float32))
        self.assertEqual(len(wave), round(8000 * 22050 / 16000))
        self.assertAlmostEqual(float(np.abs(wave).max()), 0.95, places=5)

    def test_silent_audio_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "silent.wav"
            sf.write(path, np.zeros(2048), 22050)
            with self.assertRaisesRegex(ValueError, "Silent"):
                load_wave(path, 22050)


if __name__ == "__main__":
    unittest.main()
