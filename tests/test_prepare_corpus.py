import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.prepare_corpus import append, main, read_decisions, verify


class DecisionLogTests(unittest.TestCase):
    def test_an_interrupted_write_does_not_block_resuming(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "decisions.jsonl"
            append(log, {"id": "LJ001-0001", "status": "accepted"})
            with log.open("ab") as stream:
                stream.write(b'{"id": "LJ001-0002", "sta')
            self.assertEqual(list(read_decisions(log)), ["LJ001-0001"])
            append(log, {"id": "LJ001-0002", "status": "rejected"})
            decisions = read_decisions(log)
        self.assertEqual([row["status"] for row in decisions.values()], ["accepted", "rejected"])

    def test_a_log_holding_only_a_partial_line_starts_over(self):
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "decisions.jsonl"
            log.write_bytes(b'{"id": "LJ0')
            self.assertEqual(read_decisions(log), {})
            append(log, {"id": "LJ001-0001", "status": "accepted"})
            self.assertEqual(list(read_decisions(log)), ["LJ001-0001"])


class VerifyTests(unittest.TestCase):
    def test_report_is_written_when_no_clip_is_usable(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / "LJSpeech-1.1"
            (dataset / "wavs").mkdir(parents=True)
            (dataset / "metadata.csv").write_text("LJ001-0001|a|a\n", encoding="utf-8")
            with redirect_stdout(StringIO()), self.assertRaisesRegex(SystemExit, "13,100"):
                verify(SimpleNamespace(dataset=dataset, archive=None))
            report = json.loads((Path(folder) / "integrity.json").read_text(encoding="utf-8"))
        self.assertIsNone(report["duration_range_seconds"])
        self.assertIn("unreadable audio", report["rejected"]["LJ001-0001"])


class ArgumentTests(unittest.TestCase):
    def test_nonpositive_resource_limits_stop_before_any_stage(self):
        for flag in ("--threads", "--workers", "--max-seconds"):
            with self.subTest(flag=flag), patch("sys.argv", ["prepare_corpus", "features", flag, "0"]), \
                    redirect_stderr(StringIO()), self.assertRaises(SystemExit) as stopped:
                main()
            self.assertEqual(stopped.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
