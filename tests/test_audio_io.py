import tempfile
import unittest
from pathlib import Path

from openspeech.audio.features import load_wave


class LoadWaveTests(unittest.TestCase):
    def test_corrupt_and_missing_files_raise_value_error(self):
        with tempfile.TemporaryDirectory() as folder:
            corrupt = Path(folder) / "broken.wav"
            corrupt.write_bytes(b"not a wave file")
            for path in (corrupt, Path(folder) / "missing.wav"):
                with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, path.name):
                    load_wave(path, 22050)


if __name__ == "__main__":
    unittest.main()
