import unittest
from types import SimpleNamespace
from unittest.mock import patch

from openspeech.training.monitor import MemoryGuard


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
