"""Opt-in: place silence tokens at punctuation without changing any phone."""

import re
from collections.abc import Callable

from openspeech.tokenizer import SILENCE

PAUSE_POLICY = "matched-clause-silence/v1"
BREAKS = re.compile(r"(?<=[,;:!?])\s+(?=[A-Za-z0-9\"'“‘])")


def punctuation_boundaries(text: str, phonemize: Callable[[str], list[str]],
                           full: list[str]) -> list[int]:
    parts = BREAKS.split(text.strip())
    if len(parts) < 2:
        return []
    assembled, boundaries = [], []
    for index, part in enumerate(parts):
        try:
            assembled.extend(phonemize(part))
        except ValueError:
            return []
        if index < len(parts) - 1:
            boundaries.append(len(assembled))
    if assembled != full:
        return []
    return sorted({index for index in boundaries if 0 < index < len(full)})


def insert_silence(phones: list[str], boundaries: list[int]) -> list[str]:
    starts = set(boundaries)
    return [phone for index, symbol in enumerate(phones)
            for phone in ([SILENCE, symbol] if index in starts else [symbol])]
