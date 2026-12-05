import tempfile
import unittest
from pathlib import Path

import yaml

from openspeech.data.dataset import load_manifest
from openspeech.models import OpenSpeech
from openspeech.training.adapter_data import aligned_mel_pair, load_adapter_data
from openspeech.training.checkpoint import save_checkpoint
from synthetic import VOCABULARY, tiny_config, write_cache


class AdapterProvenanceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.config = tiny_config()
        self.manifest = write_cache(self.root / "cache", self.config)
        (self.root / "config.yaml").write_text(yaml.safe_dump(self.config.to_dict()), encoding="utf-8")
        self.fingerprint = load_manifest(self.root / "cache", self.config)[1]

    def load(self, training_ids: list, fingerprint: str | None = None):
        model = OpenSpeech(self.config.model, len(VOCABULARY), self.config.audio.n_mels)
        save_checkpoint(self.root / "model.pt", {
            "kind": "quality", "updates": 3, "model": model.state_dict(), "config": self.config.to_dict(),
            "vocabulary": VOCABULARY, "training_ids": training_ids,
            "cache_manifest_sha256": fingerprint or self.fingerprint})
        return load_adapter_data(self.root / "model.pt", self.root / "cache", self.root / "config.yaml")

    def test_only_the_checkpoints_own_training_clips_are_eligible(self):
        used = self.manifest["splits"]["train"][1:3]
        model, train, _, eligible, _, updates = self.load(used)
        self.assertEqual([train.ids[index] for index in eligible], used)
        self.assertEqual(updates, 3)
        self.assertFalse(any(parameter.requires_grad for parameter in model.parameters()))
        predicted, reference = aligned_mel_pair(model, train[eligible[0]])
        self.assertEqual(predicted.shape, reference.shape)

    def test_validation_leakage_and_foreign_caches_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "original split"):
            self.load(self.manifest["splits"]["validation"])
        with self.assertRaisesRegex(ValueError, "original training checkpoint"):
            self.load(self.manifest["splits"]["train"], fingerprint="0" * 64)


if __name__ == "__main__":
    unittest.main()
