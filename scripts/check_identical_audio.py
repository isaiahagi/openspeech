import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from benchmarks.common import safe_label, sha256_file, validate_prompt_ids


def same_samples(first: Path, second: Path) -> bool:
    with sf.SoundFile(first) as a, sf.SoundFile(second) as b:
        if (a.samplerate, a.channels, a.frames) != (b.samplerate, b.channels, b.frames) or not a.frames:
            return False
        for _ in range(0, a.frames, 65536):
            if not np.array_equal(a.read(65536, dtype="float64"), b.read(65536, dtype="float64")):
                return False
    return True


def compare_audio(root: Path, first: str, second: str, prompts: list[str]) -> dict:
    if first.casefold() == second.casefold():
        raise ValueError("Choose two distinct systems")
    folders = [root / safe_label(label) for label in (first, second)]
    validate_prompt_ids([{"id": key} for key in prompts])
    if not prompts:
        raise ValueError("Choose at least one prompt")
    items = []
    for folder in folders:
        rows = json.loads((folder / "synthesis.json").read_text(encoding="utf-8"))["items"]
        validate_prompt_ids(rows)
        items.append({row["id"]: row for row in rows})
    results = {}
    for key in prompts:
        if any(key not in system for system in items):
            raise ValueError(f"{key}: missing from synthesis metadata")
        if any(items[0][key][field] != items[1][key][field] for field in ("text", "set", "category")):
            raise ValueError(f"{key}: synthesis metadata differs")
        first_file, second_file = [folder / "raw" / f"{key}.wav" for folder in folders]
        a, b = sha256_file(first_file), sha256_file(second_file)
        results[key] = {"identical": same_samples(first_file, second_file), "file_bytes_identical": a == b,
                        "first_sha256": a, "second_sha256": b}
    return {"systems": [first, second], "identical": all(row["identical"] for row in results.values()),
            "prompts": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check exact decoded audio and sample rates, independent of WAV metadata.")
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("--systems", nargs=2, required=True)
    parser.add_argument("--prompts", nargs="+", required=True)
    args = parser.parse_args()
    try:
        report = compare_audio(args.benchmark, *args.systems, args.prompts)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    if not report["identical"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
