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
