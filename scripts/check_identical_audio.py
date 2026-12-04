import argparse
import json
from pathlib import Path

from benchmarks.common import safe_label, sha256_file, validate_prompt_ids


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
        a, b = [sha256_file(folder / "raw" / f"{key}.wav") for folder in folders]
        results[key] = {"identical": a == b, "first_sha256": a, "second_sha256": b}
    return {"systems": [first, second], "identical": all(row["identical"] for row in results.values()),
            "prompts": results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that selected benchmark WAV files are byte-identical.")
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
