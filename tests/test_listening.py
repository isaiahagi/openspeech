import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from scripts.score_listening import bootstrap, main, read_ratings


class ListeningTests(unittest.TestCase):
    def test_each_listener_must_rate_each_clip_once(self):
        key = {"clips": {"a": {}, "b": {}}, "dimensions": ["clarity"]}
        rating = {"token": "a", "clarity": 4}
        other = {"token": "b", "clarity": 3}
        self.assertEqual(read_ratings({"ratings": [rating, other]}, key),
                         {"a": {"clarity": 4}, "b": {"clarity": 3}})
        for rows in ([rating], [rating, rating], [rating, other | {"clarity": 3.5}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                read_ratings({"ratings": rows}, key)

    def test_listener_bootstrap_needs_more_than_one_person(self):
        self.assertIsNone(bootstrap([5.0], seed=2026))
        self.assertEqual(bootstrap([4.0, 4.0], seed=2026), [4.0, 4.0])

class ScoringCommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.kit = Path(folder.name)
        (self.kit / "ratings").mkdir()
        key = {"kit": "abc", "dimensions": ["overall"], "clips": {"t1": {"system": "a", "prompt": "p"}}}
        (self.kit / "key.json").write_text(json.dumps(key), encoding="utf-8")

    def score(self) -> dict:
        with patch("sys.argv", ["score_listening", str(self.kit)]), redirect_stdout(StringIO()):
            main()
        return json.loads((self.kit / "results.json").read_text(encoding="utf-8"))

    def test_reports_pending_then_collected(self):
        self.assertEqual(self.score()["status"], "pending")
        ballot = {"kit": "abc", "listener": "L1", "ratings": [{"token": "t1", "overall": 4}]}
        (self.kit / "ratings" / "one.json").write_text(json.dumps(ballot), encoding="utf-8")
        report = self.score()
        self.assertEqual((report["status"], report["systems"]["a"]["overall"]["mean"]), ("collected", 4.0))

    def test_unreadable_ratings_name_the_file(self):
        bad = self.kit / "ratings" / "bad.json"
        for payload in ("{", "[]", '{"kit": "abc"}', '{"kit": "abc", "listener": "x", "ratings": [1]}'):
            bad.write_text(payload, encoding="utf-8")
            with self.subTest(payload=payload), self.assertRaisesRegex(SystemExit, "bad.json"):
                self.score()
