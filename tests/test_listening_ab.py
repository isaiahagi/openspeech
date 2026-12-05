import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from benchmarks.common import SynthesisRecorder
from scripts.listening_ab import build, count_ballot, score


class ListeningABTests(unittest.TestCase):
    def test_build_blind_kit_and_score_complete_votes(self):
        prompt = {"id": "ab-01", "text": "Compare the two clips.", "set": "dev", "category": "test"}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("system-one", "system-two"):
                recorder = SynthesisRecorder(root, name, {})
                recorder.add(prompt, np.full(512, 0.1), 22050, 0.01)
                recorder.finish(0.1)
            kit = root / "listening"
            build(root, kit, "system-one", "system-two")
            page = (kit / "kit/index.html").read_text(encoding="utf-8")
            self.assertNotIn("system-one", page)
            self.assertNotIn("system-two", page)
            self.assertEqual(score(kit)["status"], "pending")
            key = json.loads((kit / "key.json").read_text(encoding="utf-8"))
            winner = next(token for token, name in key["pairs"]["ab-01"].items() if name == "system-one")
            ballot = {"kit": key["kit"], "id": "random-id", "votes": [{"id": "ab-01", "choice": winner}]}
            self.assertEqual(count_ballot(ballot, key), (1, 0, 0))
            with self.assertRaisesRegex(ValueError, "duplicate trial"):
                count_ballot(ballot | {"votes": ballot["votes"] * 2}, key)
            (kit / "votes/vote.json").write_text(json.dumps(ballot), encoding="utf-8")
            report = score(kit)
            self.assertEqual(report["first_preference"], 1.0)
            self.assertIsNone(report["interval_95"])
            self.assertIsNone(report["official_elo"])

class ListeningABFailureTests(unittest.TestCase):
    def test_an_invalid_clip_leaves_no_partial_kit(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            for system, level in (("a", 0.2), ("b", 0.0)):  # system b is silent, so the build fails
                recorder = SynthesisRecorder(root / "bench", system, {})
                recorder.add({"id": "one", "text": "one", "set": "dev", "category": "short"},
                             np.full(2205, level), 22050, 0.1)
                recorder.finish(0.1)
            with self.assertRaisesRegex(ValueError, "Invalid mono WAV"):
                build(root / "bench", root / "kit", "a", "b")
            self.assertEqual([item.name for item in root.iterdir()], ["bench"])
