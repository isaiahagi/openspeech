import argparse
import json
from pathlib import Path

import numpy as np

from openspeech.config import load_config
from openspeech.data.dataset import load_manifest
from openspeech.data.preprocessing import read_metadata
from openspeech.tokenizer import SILENCE, EnglishPhonemizer
from openspeech.tokenizer.pauses import PAUSE_POLICY, punctuation_boundaries


def aligned_pauses(phones: list[str], durations: list[int]) -> dict[int, int]:
    if len(phones) != len(durations) or any(duration < 0 for duration in durations):
        raise ValueError("Invalid aligned durations")
    interior = {}
    total = sum(phone != SILENCE for phone in phones)
    spoken = 0
    for phone, duration in zip(phones, durations):
        if phone != SILENCE:
            spoken += 1
        elif 0 < spoken < total:
            interior[spoken] = interior.get(spoken, 0) + duration
    return interior


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit punctuation boundaries against dev audio alignments.")
    parser.add_argument("--cache", type=Path, default=Path("cache/ljspeech-full"))
    parser.add_argument("--dataset", type=Path, default=Path("datasets/ljspeech-full/LJSpeech-1.1"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    config = load_config(Path("configs/openspeech_0.2.0_full.yaml"))
    manifest, digest = load_manifest(args.cache, config)
    symbol = manifest["vocabulary"]
    texts = dict(read_metadata(args.dataset))
    phonemize = EnglishPhonemizer()
    rows = []
    ids = manifest["splits"]["validation"]
    for key in ids:
        phones = [symbol[index] for index in manifest["examples"][key]]
        full = [phone for phone in phones if phone != SILENCE]
        with np.load(args.cache / "features" / f"{key}.npz", allow_pickle=False) as features:
            pauses = aligned_pauses(phones, features["durations"].tolist())
        boundaries = punctuation_boundaries(texts[key], phonemize, full)
        rows.append({"id": key, "marked_frames": [pauses.get(i, 0) for i in boundaries],
                     "unmarked_pauses_frames": [n for i, n in pauses.items() if i not in boundaries]})
    marked = np.array([n for row in rows for n in row["marked_frames"]], dtype=float)
    unmarked = np.array([n for row in rows for n in row["unmarked_pauses_frames"]], dtype=float)
    ms_per_frame = 1000 * config.audio.hop_length / config.audio.sample_rate
    positive = marked[marked > 0] * ms_per_frame
    report = {
        "split": "validation",
        "cache_manifest_sha256": digest,
        "pause_policy": PAUSE_POLICY,
        "clips": len(ids),
        "clips_with_markers": sum(bool(row["marked_frames"]) for row in rows),
        "markers": int(marked.size),
        "markers_with_aligned_silence": int(positive.size),
        "marked_pauses_at_least_60ms": int(np.count_nonzero(positive >= 60)),
        "unmarked_pauses_at_least_60ms": int(np.count_nonzero(unmarked * ms_per_frame >= 60)),
        "median_positive_marked_ms": float(np.median(positive)) if positive.size else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({**report, "items": rows}, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
