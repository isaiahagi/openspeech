import tempfile
import unittest
from pathlib import Path

import numpy as np

from openspeech.data.dataset import CachedSpeech, collate_speech, load_manifest
from synthetic import tiny_config, write_cache


class CachedSpeechTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "cache"
        self.config = tiny_config()
        write_cache(self.root, self.config)
        manifest, _ = load_manifest(self.root, self.config)
        self.data = CachedSpeech(self.root, manifest, "train", self.config)

    def test_batches_pad_phones_and_frames_to_the_longest_clip(self):
        items = [self.data[0], self.data[2]]
        batch = collate_speech(items)
        longest = max(len(item["mel"]) for item in items)
        self.assertEqual(batch["mel"].shape, (2, longest, 80))
        self.assertEqual(batch["phone_lengths"].tolist(), [4, 4])
        self.assertEqual(batch["mel"][0, len(items[0]["mel"]):].abs().sum().item(), 0)

    def test_features_that_disagree_with_durations_are_rejected(self):
        path = self.root / "features" / f"{self.data.ids[0]}.npz"
        with np.load(path) as saved:
            features = dict(saved)
        for name, value in (("mel", features["mel"][:-1]), ("durations", features["durations"] + 1),
                            ("pitch", features["pitch"][:-1])):
            np.savez(path, **(features | {name: value}))
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, self.data.ids[0]):
                self.data[0]


if __name__ == "__main__":
    unittest.main()
