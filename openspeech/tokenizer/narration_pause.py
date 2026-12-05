"""Opt-in: add one pause at a safe clause boundary in long narration.

Questions, exclamations and sentences under 20 words are left alone. Returns
None whenever no boundary can be inserted without changing a pronunciation.
"""

import re
from collections.abc import Callable

from openspeech.tokenizer import SILENCE, Vocabulary
from openspeech.tokenizer.boundary_trace import locate_boundary
from openspeech.tokenizer.fallback import supported_phones

POLICY = "one-safe-narration-break/v1"
PAUSE_MS = 140


def narration_pause_ids(text: str, phonemize: Callable[[str], list[str]], vocabulary: Vocabulary,
                        max_phonemes: int) -> list[int] | None:
    if "?" in text or "!" in text or len(text.split()) < 20:
        return None
    full = phonemize(text)
    expected = supported_phones(full, vocabulary)
    if len(expected) + 3 > max_phonemes:
        return None
    for match in re.finditer(r"[,;](?=\s+\w)", text):
        offset = match.end()
        if min(len(text[:offset].split()), len(text[offset:].split())) < 6:
            continue
        try:
            cut, _ = locate_boundary(text, offset, phonemize, full)
        except ValueError:
            continue
        left, right = supported_phones(full[:cut], vocabulary), supported_phones(full[cut:], vocabulary)
        if left and right and left + right == expected:
            return vocabulary.encode([SILENCE, *left, SILENCE, *right, SILENCE])
    return None
