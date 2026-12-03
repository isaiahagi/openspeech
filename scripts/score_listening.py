"""Aggregate returned listening-test ratings; reports PENDING when none exist."""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path, help="Folder containing key.json and ratings/")
    args = parser.parse_args()
    key = json.loads((args.kit / "key.json").read_text(encoding="utf-8"))
    files = sorted((args.kit / "ratings").glob("*.json"))
    scores: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    listeners = set()
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("kit") != key["kit"]:
            raise SystemExit(f"{path.name} belongs to a different kit")
        if data["listener"] in listeners:
            raise SystemExit(f"Duplicate listener {data['listener']!r}")
        listeners.add(data["listener"])
        for rating in data["ratings"]:
            system = key["clips"][rating["token"]]["system"]
            for dimension in key["dimensions"]:
                value = int(rating[dimension])
                if not 1 <= value <= 5:
                    raise SystemExit(f"Out-of-range rating in {path.name}")
                scores[system][dimension].append(value)
    report = {"status": "pending" if not files else "collected", "listeners": len(listeners),
              "clips_in_kit": len(key["clips"]), "scale": "1-5 absolute category rating",
              "methodology": "blind, per-listener shuffled order, RMS-normalized, single rate", "systems": {}}
    for system, dims in sorted(scores.items()):
        report["systems"][system] = {}
        for dimension, values in dims.items():
            mean = sum(values) / len(values)
            sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
            report["systems"][system][dimension] = {"mean": mean, "ci95": 1.96 * sd / math.sqrt(len(values)),
                                                    "ratings": len(values)}
    (args.kit / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
