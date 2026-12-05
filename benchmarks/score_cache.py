"""Reuse recognizer results only for the same text, audio bytes and scoring protocol."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from benchmarks.common import sha256_file

WORD_KEYS = ("asr_hypothesis", "word_count", "char_count", "word_edits", "char_edits")
SCORE_KEYS = (*WORD_KEYS, "phone_count", "phone_edits")


def score_input(item: dict, wave: Path) -> dict:
    return {"text": item["text"], "wave_sha256": sha256_file(wave)}


def load_scores(path: Path, protocol: dict) -> dict:
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    if not isinstance(saved, dict) or saved.get("protocol") != protocol:
        return {}
    entries = saved.get("entries")
    return entries if isinstance(entries, dict) else {}


def cached_score(entry: dict | None, inputs: dict, keys: tuple[str, ...] = SCORE_KEYS) -> dict | None:
    if not isinstance(entry, dict) or entry.get("inputs") != inputs:
        return None
    scores = entry.get("scores")
    if not isinstance(scores, dict) or not all(key in scores for key in keys):
        return None
    if not isinstance(scores["asr_hypothesis"], str) or any(
        type(scores[key]) is not int or scores[key] < 0 for key in keys[1:]
    ):
        return None
    return {key: scores[key] for key in keys}


def write_scores(path: Path, protocol: dict, entries: dict) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        tmp.write_text(json.dumps({"protocol": protocol, "entries": entries}, indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
