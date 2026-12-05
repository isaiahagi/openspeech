import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import torch
import yaml

from openspeech.training.checkpoint import load_checkpoint, save_checkpoint
from scripts import train_quality
from synthetic import tiny_config, write_cache


class QualityTrainerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        config = tiny_config()
        write_cache(self.root / "cache", config)
        (self.root / "config.yaml").write_text(yaml.safe_dump(config.to_dict()), encoding="utf-8")

    def train(self, name: str, steps: int, **overrides) -> Path:
        options = {"config": self.root / "config.yaml", "cache": self.root / "cache", "output": self.root / name,
                   "clips": None, "steps": steps, "interval": 1, "milestones": [], "max_seconds": 600,
                   "resume": None, "log_every": 1, "warmup": 1, "batch_frames": None, "lr_schedule": "constant",
                   "lr_total": 10, "lr_floor": 0.1, "init_from": None, "min_available_mib": 1,
                   "pressure_wait": 0, "stop_file": None} | overrides
        with redirect_stdout(StringIO()):
            train_quality.train(Namespace(**options))
        return options["output"]

    def test_a_resumed_run_matches_an_uninterrupted_one(self):
        straight = load_checkpoint(self.train("straight", 2) / "step-00002.pt")
        first = self.train("resumed", 1) / "step-00001.pt"
        resumed = load_checkpoint(self.train("resumed", 2, resume=first) / "step-00002.pt")
        for name, value in straight["model"].items():
            self.assertTrue(torch.equal(value, resumed["model"][name]), name)

    def test_a_stop_file_ends_the_session_without_training(self):
        stop = self.root / "stop"
        stop.touch()
        output = self.train("stopped", 2, stop_file=stop)
        summary = json.loads((output / "session-00000.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["stop_reason"], summary["session_updates"]), ("stop file requested", 0))
        self.assertEqual(list(output.glob("step-*.pt")), [])

    def test_warm_start_records_its_source(self):
        source = self.train("source", 1) / "step-00001.pt"
        warm = load_checkpoint(self.train("warm", 1, init_from=source) / "step-00001.pt")
        self.assertEqual(warm["initialized_from"]["updates"], 1)
        self.assertEqual(warm["initialized_from"]["added_symbols"], [])

    def test_warm_start_from_an_epoch_checkpoint_is_explained(self):
        epoch = self.root / "epoch.pt"
        save_checkpoint(epoch, {"epoch": 1, "model": {}})
        with self.assertRaisesRegex(ValueError, "step-based training checkpoint"):
            self.train("warm", 1, init_from=epoch)


if __name__ == "__main__":
    unittest.main()
