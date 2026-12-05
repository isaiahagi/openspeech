import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from openspeech.data.dataset import load_manifest
from openspeech.models import OpenSpeech
from openspeech.training.checkpoint import save_checkpoint
from scripts.evaluate_quality import evaluate
from synthetic import VOCABULARY, tiny_config, write_cache


class EvaluationSetupTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        config = tiny_config()
        manifest = write_cache(self.root / "cache", config)
        _, fingerprint = load_manifest(self.root / "cache", config)
        model = OpenSpeech(config.model, len(VOCABULARY), config.audio.n_mels)
        save_checkpoint(self.root / "model.pt", {
            "kind": "quality", "updates": 1, "model": model.state_dict(), "config": config.to_dict(),
            "vocabulary": VOCABULARY, "cache_manifest_sha256": fingerprint,
            "training_ids": manifest["splits"]["train"]})
        self.seen = manifest["splits"]["train"][0]
        self.held_out = manifest["splits"]["validation"][0]

    def evaluate(self, clips: dict):
        (self.root / "fixed.json").write_text(json.dumps(clips), encoding="utf-8")
        evaluate(Namespace(checkpoint=self.root / "model.pt", cache=self.root / "cache",
                           output=self.root / "out", fixed=self.root / "fixed.json", cross_cache=False,
                           vocoder=self.root / "absent", vocoder_config=self.root / "absent.json"))

    def test_a_missing_vocoder_does_not_claim_the_output_folder(self):
        with self.assertRaises(FileNotFoundError):
            self.evaluate({"seen": [self.seen], "held_out": [self.held_out]})
        self.assertFalse((self.root / "out").exists())

    def test_a_misplaced_or_unknown_clip_is_rejected_before_loading_anything(self):
        for clips in ({"seen": [self.held_out], "held_out": []}, {"seen": [], "held_out": [self.seen]},
                      {"seen": ["LJ999-0001"], "held_out": []}):
            with self.subTest(clips=clips), self.assertRaisesRegex(ValueError, "violates"):
                self.evaluate(clips)
        self.assertFalse((self.root / "out").exists())


if __name__ == "__main__":
    unittest.main()
