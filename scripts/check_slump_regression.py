import argparse
import csv
import json
from pathlib import Path

from benchmarks.common import load_prompts
from benchmarks.regression import check_word_budget


def check_report(results: Path, system: str, rules: dict) -> dict:
    summary = json.loads(results.with_suffix(".json").read_text(encoding="utf-8"))
    protocol = summary.get("scoring_protocol", {})
    if not all(protocol.get(key) == value for key, value in rules["word_protocol"].items()):
        raise ValueError("Word recognition protocol does not match the regression rules")
    prompts = load_prompts(Path(rules["prompts"]), [rules["set"]])
    with results.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"system", "id", "text", "set", "category", "word_count", "word_edits"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Results CSV is missing regression fields")
        rows = [row for row in reader if row["system"] == system and row["set"] == rules["set"]]
    return {"system": system, **check_word_budget(rows, prompts, rules)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check a Monsoon candidate for known word-error regressions.")
    parser.add_argument("results", type=Path, help="Benchmark results CSV with its matching JSON summary beside it")
    parser.add_argument("--system", required=True)
    parser.add_argument("--rules", type=Path, default=Path("configs/slump_regression.json"))
    args = parser.parse_args()
    try:
        rules = json.loads(args.rules.read_text(encoding="utf-8"))
        report = check_report(args.results, args.system, rules)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
