"""Aggregate returned listening-test ratings; reports PENDING when none exist."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def bootstrap(values: list[float], seed: int) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(4000)]
    return np.quantile(draws, [0.025, 0.975]).tolist()


def read_ratings(data: dict, key: dict) -> dict:
    expected = key["clips"]
    observations = {}
    for row in data["ratings"]:
        token = row["token"]
        if token not in expected or token in observations:
            raise ValueError("Unexpected or duplicate clip rating")
        scores = {dimension: row[dimension] for dimension in key["dimensions"]}
        if any(type(value) is not int or not 1 <= value <= 5 for value in scores.values()):
            raise ValueError("Ratings must be integers from 1 to 5")
        observations[token] = scores
    if observations.keys() != expected.keys():
        raise ValueError("Incomplete rating set")
    return observations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path, help="Folder containing key.json and ratings/")
    parser.add_argument("--baseline", help="Also report paired score differences against this system")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    try:
        key = json.loads((args.kit / "key.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        parser.error(f"Cannot read the kit's key.json: {error}")
    files = sorted((args.kit / "ratings").glob("*.json"))
    tokens = defaultdict(dict)
    for token, clip in key["clips"].items():
        if clip["prompt"] in tokens[clip["system"]]:
            parser.error("Kit contains a duplicate system/prompt pair")
        tokens[clip["system"]][clip["prompt"]] = token
    if args.baseline and args.baseline not in tokens:
        parser.error("Baseline is not in the kit")
    ratings = []
    listeners = set()
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            kit, listener = data["kit"], data["listener"].strip().casefold()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise SystemExit(f"{path.name} is not a ratings file: {error!r}") from error
        if kit != key["kit"]:
            raise SystemExit(f"{path.name} belongs to a different kit")
        if not listener or listener in listeners:
            raise SystemExit("Blank or duplicate listener code")
        listeners.add(listener)
        try:
            ratings.append(read_ratings(data, key))
        except (KeyError, TypeError, ValueError) as error:
            raise SystemExit(f"Invalid ratings file {path.name}: {error}") from error
    report = {"status": "pending" if not files else "collected", "listeners": len(listeners),
              "clips_in_kit": len(key["clips"]), "scale": "1-5 absolute category rating",
              "methodology": "blind, RMS-normalized, listener-level bootstrap", "systems": {}}
    if ratings:
        means = {
            system: {dimension: [float(np.mean([row[token][dimension] for token in clips.values()]))
                                 for row in ratings] for dimension in key["dimensions"]}
            for system, clips in sorted(tokens.items())
        }
        report["systems"] = {
            system: {dimension: {"mean": float(np.mean(values)), "interval_95": bootstrap(values, args.seed),
                                 "ratings": len(values) * len(tokens[system])}
                     for dimension, values in dims.items()}
            for system, dims in means.items()
        }
        if args.baseline:
            report["baseline"] = args.baseline
            report["paired"] = {}
            for system, dims in means.items():
                if system == args.baseline or tokens[system].keys() != tokens[args.baseline].keys():
                    continue
                deltas = {dimension: [a - b for a, b in zip(values, means[args.baseline][dimension])]
                          for dimension, values in dims.items()}
                report["paired"][system] = {
                    dimension: {"delta": float(np.mean(values)), "interval_95": bootstrap(values, args.seed)}
                    for dimension, values in deltas.items()
                }
    (args.kit / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
