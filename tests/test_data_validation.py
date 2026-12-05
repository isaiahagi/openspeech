import json
import tempfile
import unittest
from pathlib import Path

from openspeech.config import load_config
from openspeech.data.preprocessing import read_metadata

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


if __name__ == "__main__":
    unittest.main()
