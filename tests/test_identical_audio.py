import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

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
                sf.write(raw / "question.wav", np.full(20, 0.5), 22050,
                         subtype="FLOAT" if label == "baseline" else "PCM_16")
            report = compare_audio(root, "baseline", "candidate", ["question"])
            self.assertTrue(report["identical"])
            self.assertFalse(report["prompts"]["question"]["file_bytes_identical"])
            sf.write(root / "candidate/raw/question.wav", np.full(20, 0.25), 22050)
            self.assertFalse(compare_audio(root, "baseline", "candidate", ["question"])["identical"])
            with self.assertRaisesRegex(ValueError, "missing"):
                compare_audio(root, "baseline", "candidate", ["other"])
