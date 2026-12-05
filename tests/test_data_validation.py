import json
import tempfile
import unittest
from pathlib import Path

from openspeech.audio.features import FEATURE_FRONTEND
from openspeech.config import PROJECT_METADATA, load_config
from openspeech.data.dataset import load_manifest
from openspeech.data.preprocessing import read_metadata
from openspeech.tokenizer import FRONTEND

ROOT = Path(__file__).resolve().parents[1]


class MetadataTests(unittest.TestCase):
    def read(self, text: str):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "metadata.csv").write_text(text, encoding="utf-8-sig")
            return read_metadata(Path(folder))

    def test_rows_are_sorted_and_blank_lines_skipped(self):
        rows = self.read("LJ001-0002|b|bee\n\nLJ001-0001|a|a|pipe\n")
        self.assertEqual(rows, [("LJ001-0001", "a|pipe"), ("LJ001-0002", "bee")])

    def test_errors_name_the_line(self):
        for text in ("LJ001-0001|a|a\nbroken row", "LJ001-0001|a|a\nLJ001-0001|a|a",
                     "LJ001-0001|a|a\n../x|a|a"):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, "line 2"):
                self.read(text)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(ROOT / "configs/openspeech_0.1.yaml")
        self.manifest = {**PROJECT_METADATA, "audio": self.config.to_dict()["audio"],
                         "feature_frontend": FEATURE_FRONTEND, "text_frontend": FRONTEND,
                         "vocabulary": ["<pad>", "<sil>", "a"],
                         "splits": {"train": ["LJ001-0001"], "validation": ["LJ001-0002"]},
                         "examples": {"LJ001-0001": [2], "LJ001-0002": [2]}}

    def load(self, manifest):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            return load_manifest(Path(folder), self.config)

    def test_valid_manifest_loads_with_a_fingerprint(self):
        manifest, fingerprint = self.load(self.manifest)
        self.assertEqual(manifest["splits"], self.manifest["splits"])
        self.assertEqual(len(fingerprint), 64)

    def test_missing_sections_are_value_errors(self):
        broken = [[], *({k: v for k, v in self.manifest.items() if k != key}
                        for key in ("splits", "examples", "vocabulary")),
                  self.manifest | {"splits": {"train": ["LJ001-0001"]}}]
        for manifest in broken:
            with self.subTest(manifest=str(manifest)[-60:]), self.assertRaises(ValueError):
                self.load(manifest)

    def test_leaking_or_unlisted_ids_are_rejected(self):
        leaking = self.manifest | {"splits": {"train": ["LJ001-0001"], "validation": ["LJ001-0001"]}}
        extra = self.manifest | {"examples": self.manifest["examples"] | {"LJ001-0003": [2]}}
        for manifest in (leaking, extra):
            with self.assertRaisesRegex(ValueError, "split"):
                self.load(manifest)


if __name__ == "__main__":
    unittest.main()
