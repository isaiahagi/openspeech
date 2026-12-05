"""Confirm evaluation prompts do not occur in the training corpus (exact or 6-word overlap)."""

import argparse
import json
import re
from pathlib import Path

from benchmarks.common import PROMPT_SETS, load_prompts
from openspeech.data.preprocessing import read_metadata
from openspeech.tokenizer.normalize import expand_text


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z' ]+", " ", expand_text(text).lower().replace("-", " ")).split()


def overlaps(prompts: list[dict], references: list[list[str]], ngram: int) -> dict:
    if ngram < 1:
        raise ValueError("N-gram size must be positive")
    sentences = {tuple(row) for row in references}
    grams = {tuple(row[i:i + ngram]) for row in references for i in range(len(row) - ngram + 1)}
    report = {}
    for prompt in prompts:
        tokens = words(prompt["text"])
        exact = tuple(tokens) in sentences
        hits = sorted({" ".join(tokens[i:i + ngram]) for i in range(len(tokens) - ngram + 1)
                       if tuple(tokens[i:i + ngram]) in grams})
        if exact or hits:
            report[prompt["id"]] = {"exact": exact, "shared_ngrams": hits}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/ljspeech-full/LJSpeech-1.1"))
    parser.add_argument("--prompts", type=Path, default=Path("configs/eval_prompts.json"))
    parser.add_argument("--against", type=Path, action="append", default=[],
                        help="Also compare against an existing prompt manifest; repeat for multiple manifests")
    parser.add_argument("--ngram", type=int, default=6)
    args = parser.parse_args()
    if args.ngram < 1:
        parser.error("--ngram must be positive")
    try:
        prompts = load_prompts(args.prompts, sorted(PROMPT_SETS))
        corpus = [words(text) for _, text in read_metadata(args.dataset)]
    except (OSError, ValueError) as error:
        parser.error(str(error))
    report = overlaps(prompts, corpus, args.ngram)
    existing = {}
    for path in args.against:
        other = load_prompts(path, sorted(PROMPT_SETS))
        existing[str(path)] = {"prompts_checked": len(other),
                              "overlaps": overlaps(prompts, [words(item["text"]) for item in other], args.ngram)}
    print(json.dumps({"prompts_checked": len(prompts), "corpus_sentences": len(corpus),
                      "ngram": args.ngram, "overlaps": report, "existing_prompt_checks": existing}, indent=2))
    if report or any(item["overlaps"] for item in existing.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
