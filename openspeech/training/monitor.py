"""System-memory guard and JSONL telemetry shared by the bounded trainers.

The guard never lowers its reserve. Under pressure it asks the caller to save a
checkpoint, then waits for the reserve (plus hysteresis) to return before
continuing; if memory does not recover within the wait budget, the session
stops cleanly with its checkpoint already on disk.
"""

import json
import time
from pathlib import Path

import psutil

MIB = 1024**2


class MemoryGuard:
    def __init__(self, reserve_mib: int = 640, process_limit_mib: int = 2500,
                 recover_mib: int = 384, max_wait_seconds: float = 900, poll_seconds: float = 10):
        if min(reserve_mib, process_limit_mib) < 1 or recover_mib < 0 or max_wait_seconds < 0 or poll_seconds <= 0:
            raise ValueError("Memory guard thresholds must be positive")
        self.reserve = reserve_mib * MIB
        self.recover = (reserve_mib + recover_mib) * MIB
        self.process_limit = process_limit_mib * MIB
        self.max_wait = max_wait_seconds
        self.poll = poll_seconds
        self.process = psutil.Process()
        self.waited_seconds = 0.0
        self.pressure_events = 0
        self.min_available_mib = float("inf")

    def snapshot(self) -> dict:
        memory = self.process.memory_info()
        system = psutil.virtual_memory()
        available = system.available / MIB
        self.min_available_mib = min(self.min_available_mib, available)
        return {
            "rss_mib": memory.rss / MIB,
            "peak_working_set_mib": getattr(memory, "peak_wset", memory.rss) / MIB,
            "private_mib": getattr(memory, "private", memory.rss) / MIB,
            "system_available_mib": available,
            "system_percent": system.percent,
        }

    def process_violation(self) -> str | None:
        rss = self.process.memory_info().rss
        if rss > self.process_limit:
            return f"training process RAM limit ({rss / MIB:.0f} MiB RSS)"
        return None

    def under_pressure(self) -> bool:
        return psutil.virtual_memory().available < self.reserve

    def wait_for_recovery(self, log=print, *, deadline: float | None = None) -> str | None:
        """Block until available RAM exceeds reserve + hysteresis; return a stop reason on timeout."""
        self.pressure_events += 1
        started = time.perf_counter()
        available = psutil.virtual_memory().available
        log(f"Memory pressure: {available / MIB:.0f} MiB available; pausing (up to {self.max_wait:.0f} s)")
        while True:
            now = time.perf_counter()
            waited = now - started
            if deadline is not None and now >= deadline:
                self.waited_seconds += waited
                return "session time limit"
            if available >= self.recover:
                break
            if waited >= self.max_wait:
                self.waited_seconds += waited
                return f"system RAM pressure ({available / MIB:.0f} MiB available after {waited:.0f} s wait)"
            wake = min(self.poll, self.max_wait - waited)
            if deadline is not None:
                wake = min(wake, deadline - now)
            time.sleep(wake)
            available = psutil.virtual_memory().available
        waited = time.perf_counter() - started
        self.waited_seconds += waited
        log(f"Memory recovered to {available / MIB:.0f} MiB after {waited:.0f} s; resuming")
        return None


class JsonlLog:
    """Append-only, line-buffered JSON log that survives interruption."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("a", encoding="utf-8", buffering=1)

    def write(self, **record) -> None:
        self.stream.write(json.dumps({"time": time.time(), **record}) + "\n")

    def close(self) -> None:
        self.stream.close()
