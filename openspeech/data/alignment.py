"""Convert externally forced-aligned TextGrid intervals to mel-frame counts."""

import math
import unicodedata
from pathlib import Path

import numpy as np
from praatio import textgrid

from openspeech.config import AudioConfig
from openspeech.tokenizer import SILENCE

SILENCE_LABELS = {"", "sil", "sp", "<sil>"}
TIME_TOLERANCE = 0.001  # Ignore sub-millisecond boundary discrepancies.


def aligned_durations(path: Path, tier: str, expected: list[str], num_samples: int,
                      num_frames: int, config: AudioConfig) -> tuple[list[str], np.ndarray]:
    grid = textgrid.openTextgrid(str(path), includeEmptyIntervals=True)
    entries = grid.getTier(tier).entries
    duration = num_samples / config.sample_rate
    intervals: list[tuple[str, float]] = []
    cursor = 0.0

    def append(label: str, end: float) -> None:
        if label == SILENCE and intervals and intervals[-1][0] == SILENCE:
            intervals[-1] = (label, end)
        else:
            intervals.append((label, end))

    for start, end, raw_label in entries:
        if (not math.isfinite(start) or not math.isfinite(end) or start >= end
                or start < cursor - TIME_TOLERANCE or end > duration + TIME_TOLERANCE):
            raise ValueError(f"Invalid or overlapping interval: {(start, end, raw_label)}")
        label = unicodedata.normalize("NFC", raw_label.strip())
        if label in SILENCE_LABELS:
            label = SILENCE
        if start > cursor + TIME_TOLERANCE:
            append(SILENCE, min(start, duration))
        end = min(end, duration)
        if end <= cursor:
            raise ValueError("Interval has no audio after boundary correction")
        append(label, end)
        cursor = end
    if duration > cursor:
        append(SILENCE, duration)

    observed = [label for label, _ in intervals if label != SILENCE]
    if observed != expected:
        raise ValueError(f"Aligned phones differ from OpenSpeech phones: {observed!r} != {expected!r}")
    centers = (np.arange(num_frames, dtype=np.float64) + 0.5) * config.hop_length / config.sample_rate
    ends = np.asarray([end for _, end in intervals])
    counts = np.diff(np.searchsorted(centers, ends, side="left"), prepend=0)
    phones = []
    durations = []
    for (label, _), count in zip(intervals, counts):
        if not count and label == SILENCE:
            continue
        phones.append(label)
        durations.append(count)
    if sum(durations) != num_frames:
        raise ValueError("Alignment does not cover every mel frame")
    return phones, np.asarray(durations, dtype=np.int64)
