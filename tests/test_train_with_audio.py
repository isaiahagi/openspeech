import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import train_with_audio


class TrainingAudioTests(unittest.TestCase):
    def test_time_limit_resumes_without_missing_milestone_audio(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            start = root / "step-17087.pt"
            start.touch()
            args = Namespace(resume=start, steps=20000, stop_file=root / "stop",
                             config="config", cache="cache", session_seconds=7100,
                             audio_output=root / "audio", audio_threads=4, max_sessions=2)
            ends = iter([(19000, "session time limit"), (20000, "target reached")])
            events = []

            def fake_run(module, *argv):
                events.append((module, argv))
                if module == "scripts.train_quality":
                    update, reason = next(ends)
                    (root / f"step-{update:05}.pt").touch()
                    (root / f"session-{update:05}.json").write_text(
                        json.dumps({"updates": update, "stop_reason": reason}), encoding="utf-8")

            with patch.object(train_with_audio, "run", side_effect=fake_run):
                train_with_audio.train(args)
            self.assertEqual([row[0] for row in events],
                             ["scripts.train_quality", "scripts.train_quality", "scripts.synthesize_prompts"])
            self.assertIn(root / "step-19000.pt", events[1][1])
            self.assertIn(root / "step-20000.pt", events[2][1])
            self.assertFalse((root / ".train-with-audio.lock").exists())

    def test_a_stale_lock_is_explained_and_left_in_place(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            (root / "step-05000.pt").touch()
            lock = root / ".train-with-audio.lock"
            lock.touch()
            args = Namespace(resume=root / "step-05000.pt", steps=10000, stop_file=root / "stop")
            with self.assertRaisesRegex(ValueError, "delete that file"):
                train_with_audio.train(args)
            self.assertTrue(lock.exists())
