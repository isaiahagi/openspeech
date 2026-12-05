import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openspeech.training.monitor import MIB, JsonlLog, MemoryGuard


class MemoryGuardTests(unittest.TestCase):
    def test_wait_does_not_exceed_session_deadline(self):
        guard = MemoryGuard(poll_seconds=10)
        with (
            patch("openspeech.training.monitor.psutil.virtual_memory", return_value=SimpleNamespace(available=0)),
            patch("openspeech.training.monitor.time.perf_counter", side_effect=[0, 0, 3]),
            patch("openspeech.training.monitor.time.sleep") as sleep,
        ):
            result = guard.wait_for_recovery(log=lambda _: None, deadline=3)
        sleep.assert_called_once_with(3)
        self.assertEqual(result, "session time limit")
        self.assertEqual(guard.waited_seconds, 3)

    def test_recovery_needs_the_reserve_plus_hysteresis(self):
        guard = MemoryGuard(reserve_mib=100, recover_mib=50, poll_seconds=1)
        readings = [SimpleNamespace(available=mib * MIB) for mib in (50, 120, 160)]
        with (
            patch("openspeech.training.monitor.psutil.virtual_memory", side_effect=readings),
            patch("openspeech.training.monitor.time.sleep") as sleep,
        ):
            self.assertIsNone(guard.wait_for_recovery(log=lambda _: None))
        self.assertEqual(sleep.call_count, 2)  # 120 MiB is above the reserve but not enough to resume
        self.assertEqual(guard.pressure_events, 1)

    def test_gives_up_after_the_wait_budget_and_reports_why(self):
        guard = MemoryGuard(max_wait_seconds=0)
        with patch("openspeech.training.monitor.psutil.virtual_memory",
                   return_value=SimpleNamespace(available=0)):
            self.assertIn("RAM pressure", guard.wait_for_recovery(log=lambda _: None))

    def test_invalid_thresholds_are_rejected(self):
        for kwargs in ({"reserve_mib": 0}, {"process_limit_mib": 0}, {"recover_mib": -1},
                       {"max_wait_seconds": -1}, {"poll_seconds": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MemoryGuard(**kwargs)


class TelemetryLogTests(unittest.TestCase):
    def test_records_are_appended_across_sessions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run" / "telemetry.jsonl"
            for update in (1, 2):
                log = JsonlLog(path)
                log.write(event="train", updates=update)
                log.close()
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([record["updates"] for record in records], [1, 2])
        self.assertTrue(all("time" in record for record in records))
