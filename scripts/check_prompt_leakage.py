"""Confirm evaluation prompts do not occur in the training corpus (exact or 6-word overlap)."""

import argparse
import json
import re
from pathlib import Path

from openspeech.data.preprocessing import read_metadata
from openspeech.tokenizer.normalize import expand_text


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z' ]+", " ", expand_text(text).lower().replace("-", " ")).split()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/ljspeech-full/LJSpeech-1.1"))
    parser.add_argument("--prompts", type=Path, default=Path("configs/eval_prompts.json"))
    parser.add_argument("--ngram", type=int, default=6)
    args = parser.parse_args()
    corpus = [words(text) for _, text in read_metadata(args.dataset)]
    sentences = {" ".join(w) for w in corpus}
    grams = {" ".join(w[i:i + args.ngram]) for w in corpus for i in range(len(w) - args.ngram + 1)}
    report = {}
    for prompt in json.loads(args.prompts.read_text(encoding="utf-8"))["prompts"]:
        w = words(prompt["text"])
        hits = [" ".join(w[i:i + args.ngram]) for i in range(len(w) - args.ngram + 1)
                if " ".join(w[i:i + args.ngram]) in grams]
        if " ".join(w) in sentences or hits:
            report[prompt["id"]] = {"exact": " ".join(w) in sentences, "shared_ngrams": hits}
    print(json.dumps({"prompts_checked": len(json.loads(args.prompts.read_text(encoding='utf-8'))["prompts"]),
                      "corpus_sentences": len(corpus), "ngram": args.ngram, "overlaps": report}, indent=2))
    if report:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
