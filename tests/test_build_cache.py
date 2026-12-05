import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf

from openspeech.data.ctc import write_textgrid
from openspeech.data.dataset import CachedSpeech, load_manifest
from openspeech.data.preprocessing import build_cache
from synthetic import tiny_config

RATE = 22050
FRAMES = 40


class BuildCacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "data" / "wavs").mkdir(parents=True)
        (self.root / "align").mkdir()
        tiny = tiny_config()
        self.config = replace(tiny, model=replace(tiny.model, max_phone_frames=32))
        samples = FRAMES * self.config.audio.hop_length
        duration = samples / RATE
        rows = []
        for index in range(3):
            key = f"LJ001-{index + 1:04}"
            tone = 0.3 * np.sin(2 * np.pi * (120 + 20 * index) * np.arange(samples) / RATE)
            sf.write(self.root / "data" / "wavs" / f"{key}.wav", tone, RATE)
            write_textgrid(self.root / "align" / f"{key}.TextGrid",
                           [(0.0, duration / 2, "a"), (duration / 2, duration, "b")], duration, "phones")
            rows.append(f"{key}|text {index}|text {index}")
        (self.root / "data" / "metadata.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    def build(self, output: str = "cache"):
        with self.assertLogs("openspeech.data.preprocessing"):
            build_cache(self.root / "data", self.root / "align", self.root / output, self.config,
                        lambda text: ["a", "b"])

    def test_cache_round_trips_through_the_dataset_loader(self):
        self.build()
        manifest, _ = load_manifest(self.root / "cache", self.config)
        data = CachedSpeech(self.root / "cache", manifest, "train", self.config)
        self.assertEqual(manifest["vocabulary"], ["<pad>", "<sil>", "a", "b"])
        self.assertEqual(len(data) + len(manifest["splits"]["validation"]), 3)
        self.assertEqual((int(data[0]["durations"].sum()), len(data[0]["mel"])), (FRAMES, FRAMES))
        self.assertTrue(data[0]["voiced"].any())

    def test_failures_leave_no_partial_cache(self):
        (self.root / "data" / "wavs" / "LJ001-0003.wav").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "LJ001-0003"):
            build_cache(self.root / "data", self.root / "align", self.root / "cache", self.config,
                        lambda text: ["a", "b"])
        self.assertEqual(sorted(item.name for item in self.root.iterdir()), ["align", "data"])
        (self.root / "align" / "LJ001-0002.TextGrid").unlink()
        with self.assertRaisesRegex(ValueError, "1 missing TextGrids"):
            build_cache(self.root / "data", self.root / "align", self.root / "cache", self.config,
                        lambda text: ["a", "b"])


if __name__ == "__main__":
    unittest.main()
