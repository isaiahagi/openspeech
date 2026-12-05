import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import torch

from openspeech.training.checkpoint import load_checkpoint
from openspeech.training.engine import train
from synthetic import tiny_config, write_cache

CPU = torch.device("cpu")


class EpochTrainerTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.config = tiny_config()
        write_cache(self.root / "cache", self.config)

    def run_training(self, name: str, epochs: int, resume: Path | None = None) -> Path:
        config = replace(self.config, training=replace(self.config.training, epochs=epochs))
        output = self.root / f"{name}.pt"
        with self.assertLogs("openspeech.training.engine"):
            train(config, self.root / "cache", output, self.root / f"logs-{name}", CPU, resume)
        return output

    def test_resuming_matches_an_uninterrupted_run_exactly(self):
        straight = load_checkpoint(self.run_training("straight", 2))
        first = self.run_training("resumed", 1)
        resumed = load_checkpoint(self.run_training("resumed", 2, resume=first))
        self.assertEqual((resumed["epoch"], resumed["updates"]), (2, straight["updates"]))
        for name, value in straight["model"].items():
            self.assertTrue(torch.equal(value, resumed["model"][name]), name)


if __name__ == "__main__":
    unittest.main()
