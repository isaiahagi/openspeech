import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from openspeech.training.checkpoint import CHECKPOINT_METADATA, load_checkpoint, save_checkpoint


class DamagedCheckpointTests(unittest.TestCase):
    def test_garbage_empty_and_truncated_files_are_value_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            for name, payload in (("garbage.pt", b"not a checkpoint"), ("empty.pt", b""),
                                  ("truncated.pt", b"PK\x03\x04trunc")):
                path = Path(folder) / name
                path.write_bytes(payload)
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                    load_checkpoint(path)

class CheckpointContractTests(unittest.TestCase):
    def test_a_failed_save_keeps_the_previous_file_and_leaves_no_temporary(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "latest.pt"
            save_checkpoint(path, {"epoch": 1})
            original = path.read_bytes()
            with patch("torch.save", side_effect=OSError("disk full")), self.assertRaises(OSError):
                save_checkpoint(path, {"epoch": 2})
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual([item.name for item in path.parent.iterdir()], ["latest.pt"])

    def test_metadata_from_another_frontend_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "other.pt"
            for key in ("project", "format", "feature_frontend", "text_frontend"):
                torch.save({**CHECKPOINT_METADATA, "epoch": 1, key: "different"}, path)
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "compatible"):
                    load_checkpoint(path)


if __name__ == "__main__":
    unittest.main()
