import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from benchmarks.paired import paired_deltas


def compare_categories(reference: list[dict], candidate: list[dict], *, draws: int, seed: int) -> dict:
    categories = sorted({row["category"] for row in reference})
    result = {}
    for category in categories:
        baseline = [row for row in reference if row["category"] == category]
        chosen = [row for row in candidate if row["category"] == category]
        metrics = paired_deltas(baseline, chosen, draws=draws, seed=seed, include_timing=False)
        if len(baseline) == 1:
            for values in metrics.values():
                values["interval_95"] = None
        result[category] = {"prompts": len(baseline), "metrics": metrics}
    return result


def compare_prompts(reference: list[dict], candidate: list[dict]) -> list[dict]:
    by_id = {row["id"]: row for row in candidate}
    results = []
    for first in reference:
        second = by_id[first["id"]]
        before, after = int(first["word_edits"]), int(second["word_edits"])
        results.append({
            "id": first["id"], "category": first["category"], "text": first["text"],
            "word_count": int(first["word_count"]), "baseline_word_edits": before,
            "candidate_word_edits": after, "word_edit_delta": after - before,
            "baseline_hypothesis": first.get("asr_hypothesis"),
            "candidate_hypothesis": second.get("asr_hypothesis"),
        })
    return sorted(results, key=lambda row: (-row["word_edit_delta"], row["id"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare benchmark systems on matched prompts.")
    parser.add_argument("results", type=Path, help="results.csv from one score_benchmark run")
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidates", required=True, nargs="+")
    parser.add_argument("--sets", choices=["showcase", "dev", "final"], nargs="+", default=["showcase", "dev"])
    parser.add_argument("--draws", type=int, choices=range(1, 20001), default=10000, metavar="1..20000")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--intelligibility-only", action="store_true",
                        help="Omit timing comparisons when renders used different timing conditions")
    parser.add_argument("--by-category", action="store_true", help="Also report paired recognition metrics by category")
    parser.add_argument("--by-prompt", action="store_true", help="Report prompt-level changes, largest regressions first")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    systems = defaultdict(list)
    try:
        with args.results.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["set"] in args.sets:
                    systems[row["system"]].append(row)
    except OSError as error:
        parser.error(f"Cannot read results: {error}")
    except KeyError as error:
        parser.error(f"{args.results} is not a results CSV; missing column {error}")
    needed = {args.baseline, *args.candidates}
    if missing := needed - systems.keys():
        parser.error(f"Systems not present in the selected sets: {', '.join(sorted(missing))}")
    reference = systems[args.baseline]
    if missing_sets := set(args.sets) - {row["set"] for row in reference}:
        parser.error(f"Baseline has no prompts for: {', '.join(sorted(missing_sets))}")
    try:
        comparisons = {
            name: paired_deltas(reference, systems[name], draws=args.draws, seed=args.seed,
                                include_timing=not args.intelligibility_only)
            for name in args.candidates
        }
        categories = ({
            name: compare_categories(reference, systems[name], draws=args.draws, seed=args.seed)
            for name in args.candidates
        } if args.by_category else None)
    except ValueError as error:
        parser.error(str(error))
    report = {"baseline": args.baseline, "sets": args.sets, "prompts": len(reference),
              "draws": args.draws, "seed": args.seed, "comparisons": comparisons}
    if categories is not None:
        report["categories"] = categories
    if args.by_prompt:
        report["prompt_deltas"] = {name: compare_prompts(reference, systems[name]) for name in args.candidates}
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
