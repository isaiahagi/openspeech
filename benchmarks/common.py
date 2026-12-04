"""Shared benchmark helpers with no PyTorch dependency (usable from the competitor venv).

Every synthesizer writes the same layout so one scorer can compare systems:

    <out>/<system>/raw/<prompt id>.wav         untouched model output
    <out>/<system>/normalized/<prompt id>.wav  RMS-normalized copy for listening only
    <out>/<system>/synthesis.json              timings, RAM, sizes, provenance
"""

import hashlib
import json
import platform
import sys
import time
from pathlib import Path, PureWindowsPath

import numpy as np
import psutil
import soundfile as sf

try:
    import resource
except ImportError:
    resource = None

LISTENING_RMS_DBFS = -20.0
PEAK_CEILING = 0.89  # about -1 dBFS
PROMPT_SETS = {"showcase", "dev", "final"}


def process_ram_mib(process: psutil.Process) -> tuple[float, str]:
    memory = process.memory_info()
    if hasattr(memory, "peak_wset"):
        return memory.peak_wset / 1024**2, "windows_peak_working_set"
    if resource is not None and sys.platform in {"linux", "darwin"}:
        high_water = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if high_water > 0:
            units = 1024**2 if sys.platform == "darwin" else 1024
            return high_water / units, "process_peak_rss"
    return memory.rss / 1024**2, "current_rss_fallback"


def load_prompts(path: Path, sets: list[str]) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts = payload.get("prompts") if isinstance(payload, dict) else None
    if not isinstance(prompts, list) or not prompts:
        raise ValueError(f"{path} must contain a nonempty prompts array")
    for index, prompt in enumerate(prompts, start=1):
        if (not isinstance(prompt, dict) or any(not isinstance(prompt.get(key), str) or not prompt[key].strip()
                                                for key in ("id", "text", "category", "set"))
                or prompt["set"] not in PROMPT_SETS):
            raise ValueError(f"{path}: invalid prompt at position {index}")
    validate_prompt_ids(prompts)
    chosen = [p for p in prompts if p["set"] in sets]
    if not chosen:
        raise ValueError(f"No prompts in sets {sets}")
    return chosen


def safe_label(value: str) -> str:
    if not value or not value[0].isalnum() or not all(
        char.isascii() and (char.isalnum() or char in "-_.") for char in value
    ) or value.endswith(".") or PureWindowsPath(value).is_reserved():
        raise ValueError(f"Invalid benchmark label: {value!r}")
    return value


def validate_prompt_ids(items: list[dict]) -> None:
    ids = [safe_label(item["id"]).casefold() for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate prompt IDs")


def normalize_for_listening(wave: np.ndarray) -> np.ndarray:
    """Scale to a common RMS, then cap the peak; raw files stay untouched for diagnostics."""
    wave = np.asarray(wave, dtype=np.float64)
    rms = float(np.sqrt(np.mean(wave**2))) if wave.size else 0.0
    if rms == 0:
        return wave.astype(np.float32)
    scaled = wave * (10 ** (LISTENING_RMS_DBFS / 20) / rms)
    peak = float(np.abs(scaled).max())
    if peak > PEAK_CEILING:
        scaled *= PEAK_CEILING / peak
    return scaled.astype(np.float32)


def audio_stats(wave: np.ndarray, rate: int) -> dict:
    """Amplitude, clipping and silence measurements on the raw output."""
    wave = np.asarray(wave, dtype=np.float64)
    peak = float(np.abs(wave).max()) if wave.size else 0.0
    hop = max(1, rate // 100)  # 10 ms frames
    frames = len(wave) // hop
    energy = np.sqrt(np.mean(wave[:frames * hop].reshape(frames, hop) ** 2, axis=1)) if frames else np.zeros(0)
    threshold = max(peak * 10 ** (-40 / 20), 1e-4)
    active = np.flatnonzero(energy > threshold)
    if active.size:
        leading = active[0] * hop / rate
        trailing = (frames - 1 - active[-1]) * hop / rate
        inner = energy[active[0]:active[-1] + 1] <= threshold
        runs, longest, run = 0, 0, 0
        for quiet in inner:
            run = run + 1 if quiet else 0
            longest = max(longest, run)
        pauses = np.diff(np.r_[0, inner.astype(np.int8), 0])
        runs = int((pauses == 1).sum())
        longest_pause = longest * hop / rate
        silence_fraction = float(inner.mean())
    else:
        leading = trailing = len(wave) / rate
        runs, longest_pause, silence_fraction = 0, 0.0, 1.0
    return {
        "seconds": len(wave) / rate, "sample_rate": rate, "peak": peak,
        "rms": float(np.sqrt(np.mean(wave**2))) if wave.size else 0.0,
        "clipped_fraction": float(np.mean(np.abs(wave) >= 0.999)) if wave.size else 0.0,
        "leading_silence_s": leading, "trailing_silence_s": trailing,
        "internal_pauses": runs, "longest_pause_s": longest_pause,
        "internal_silence_fraction": silence_fraction,
    }


class SynthesisRecorder:
    """Writes raw/normalized WAVs and per-prompt timing, then a synthesis.json summary."""

    def __init__(self, output: Path, system: str, provenance: dict):
        self.root = Path(output) / safe_label(system)
        if self.root.exists():
            raise FileExistsError(f"{self.root} exists; use a new benchmark directory")
        (self.root / "raw").mkdir(parents=True)
        (self.root / "normalized").mkdir()
        self.system = system
        self.provenance = provenance
        self.items = []
        self.prompt_ids: set[str] = set()
        self.process = psutil.Process()
        self.started = time.perf_counter()

    def add(self, prompt: dict, wave: np.ndarray, rate: int, seconds: float, *,
            stage_seconds: dict[str, float] | None = None) -> None:
        prompt_id = safe_label(prompt["id"])
        canonical = prompt_id.casefold()
        if canonical in self.prompt_ids:
            raise ValueError(f"{self.system} already recorded prompt {prompt_id}")
        wave = np.asarray(wave, dtype=np.float32)
        if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all():
            raise ValueError(f"{self.system} returned invalid audio for {prompt['id']}")
        if rate <= 0 or not np.isfinite(seconds) or seconds < 0:
            raise ValueError(f"{self.system} returned invalid rate or timing for {prompt_id}")
        if stage_seconds and any(not np.isfinite(value) or value < 0 for value in stage_seconds.values()):
            raise ValueError(f"{self.system} returned invalid stage timing for {prompt_id}")
        sf.write(self.root / "raw" / f"{prompt_id}.wav", wave, rate, subtype="FLOAT")
        sf.write(self.root / "normalized" / f"{prompt_id}.wav", normalize_for_listening(wave), rate,
                 subtype="PCM_16")
        stats = audio_stats(wave, rate)
        self.items.append({"id": prompt["id"], "set": prompt["set"], "category": prompt["category"],
                           "text": prompt["text"], "synthesis_seconds": seconds,
                           "rtf": seconds / stats["seconds"], **stats})
        self.prompt_ids.add(canonical)
        if stage_seconds is not None:
            self.items[-1]["stage_seconds"] = stage_seconds

    def finish(self, load_seconds: float, extra: dict | None = None) -> dict:
        if not self.items or not np.isfinite(load_seconds) or load_seconds < 0:
            raise ValueError("Cannot finish a synthesis run without prompts and valid load timing")
        peak_mib, memory_metric = process_ram_mib(self.process)
        audio = sum(item["seconds"] for item in self.items)
        compute = sum(item["synthesis_seconds"] for item in self.items)
        stages: dict[str, float] = {}
        for item in self.items:
            for name, elapsed in item.get("stage_seconds", {}).items():
                stages[name] = stages.get(name, 0.0) + elapsed
        summary = {
            "system": self.system, **self.provenance, **(extra or {}),
            "prompts": len(self.items), "audio_seconds": audio, "synthesis_seconds": compute,
            "aggregate_rtf": compute / audio if audio else None,
            "median_rtf": float(np.median([item["rtf"] for item in self.items])),
            "p95_rtf": float(np.percentile([item["rtf"] for item in self.items], 95)),
            "p95_synthesis_seconds": float(np.percentile([item["synthesis_seconds"] for item in self.items], 95)),
            "load_seconds": load_seconds,
            "peak_process_ram_mib": peak_mib,
            "process_ram_metric": memory_metric,
            "host": {"cpu": platform.processor(), "logical_cpus": psutil.cpu_count(),
                     "physical_cpus": psutil.cpu_count(logical=False), "os": platform.platform(),
                     "python": platform.python_version()},
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "items": self.items,
        }
        if stages:
            summary["stage_seconds"] = stages
        (self.root / "synthesis.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return summary


def file_megabytes(*paths: Path) -> float:
    return sum(Path(p).stat().st_size for p in paths) / 1024**2


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()
