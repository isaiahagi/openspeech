import tempfile
import unittest
from pathlib import Path

from openspeech.training.checkpoint import load_checkpoint


class DamagedCheckpointTests(unittest.TestCase):
    def test_garbage_empty_and_truncated_files_are_value_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, payload in (("garbage.pt", b"not a checkpoint"), ("empty.pt", b""),
                                  ("truncated.pt", b"PK\x03\x04trunc")):
                path = Path(folder) / name
                path.write_bytes(payload)
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                    load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
