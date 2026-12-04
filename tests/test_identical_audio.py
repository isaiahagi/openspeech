import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.check_identical_audio import compare_audio


class IdenticalAudioTests(unittest.TestCase):
    def test_distinguishes_identical_audio_output_from_matching_text(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            item = {"id": "question", "text": "Is this unchanged?", "set": "dev", "category": "question"}
            for label in ("baseline", "candidate"):
                raw = root / label / "raw"
                raw.mkdir(parents=True)
                (raw.parent / "synthesis.json").write_text(json.dumps({"items": [item]}), encoding="utf-8")
                (raw / "question.wav").write_bytes(b"original")
            self.assertTrue(compare_audio(root, "baseline", "candidate", ["question"])["identical"])
            (root / "candidate/raw/question.wav").write_bytes(b"changed")
            self.assertFalse(compare_audio(root, "baseline", "candidate", ["question"])["identical"])
            with self.assertRaisesRegex(ValueError, "missing"):
                compare_audio(root, "baseline", "candidate", ["other"])
