import tempfile
import unittest
from pathlib import Path

from scripts.prepare_corpus import append, read_decisions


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


if __name__ == "__main__":
    unittest.main()
