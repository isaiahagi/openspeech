import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

from scripts.prepare_corpus import append, manifest

IDS = [f"LJ001-{index:04}" for index in range(1, 6)]


class CorpusManifestTests(unittest.TestCase):
    def test_test_split_stays_out_of_the_training_manifest(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            dataset, work, cache, splits = (root / name for name in ("data", "work", "cache", "splits"))
            for directory in (dataset, work, cache / "features", splits):
                directory.mkdir(parents=True)
            (dataset / "metadata.csv").write_text("".join(f"{key}|x|x\n" for key in IDS), encoding="utf-8")
            for index, key in enumerate(IDS):
                # The fourth clip is a dev clip with a phone no training clip contains.
                phones = ["z"] if index == 3 else ["a"]
                (cache / "features" / f"{key}.npz").touch()
                append(cache / "index.jsonl", {"id": key, "status": "ok", "phones": phones, "frames": 10,
                                               "seconds": 0.1, "sha256": "00" * 32})
                append(work / "decisions.jsonl", {"id": key, "status": "accepted"})
            (splits / "ljspeech-full-dev.txt").write_text(f"{IDS[2]}\n{IDS[3]}\n", encoding="utf-8")
            (splits / "ljspeech-full-test.txt").write_text(f"{IDS[4]}\n", encoding="utf-8")
            with redirect_stdout(StringIO()):
                manifest(SimpleNamespace(dataset=dataset, work=work, cache=cache, splits=splits))
            training = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
            held_out = json.loads((cache / "test-split.json").read_text(encoding="utf-8"))
            stats = json.loads((cache / "stats.json").read_text(encoding="utf-8"))
        self.assertEqual(training["splits"], {"train": IDS[:2], "validation": [IDS[2]]})
        self.assertNotIn(IDS[4], training["examples"])
        self.assertEqual(held_out["ids"], [IDS[4]])
        self.assertIn("'z'", stats["split_exclusions"][IDS[3]])


if __name__ == "__main__":
    unittest.main()
