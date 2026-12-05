import tempfile
import unittest
from pathlib import Path

import soundfile as sf
import torch

from openspeech.audio.wav import write_wav


class WriteWavTests(unittest.TestCase):
    def test_writes_clipped_16_bit_audio_into_new_folders(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "folder" / "out.wav"
            write_wav(path, torch.tensor([0.0, 0.5, 2.0, -2.0], requires_grad=True), 22050)
            samples, rate = sf.read(path, dtype="float32")
            info = sf.info(path)
        self.assertEqual((rate, info.subtype, info.channels), (22050, "PCM_16", 1))
        self.assertEqual(len(samples), 4)
        self.assertAlmostEqual(float(samples[1]), 0.5, places=3)
        self.assertAlmostEqual(float(samples[2]), 1.0, places=3)
        self.assertAlmostEqual(float(samples[3]), -1.0, places=3)


if __name__ == "__main__":
    unittest.main()
