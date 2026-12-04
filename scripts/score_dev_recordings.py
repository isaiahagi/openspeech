import argparse
import json
from pathlib import Path

import torch

from openspeech.audio.word_recognition import MODEL, REVISION, WordRecognizer
from openspeech.config import load_config
from openspeech.data.dataset import load_manifest
from openspeech.data.preprocessing import read_metadata
from scripts.score_benchmark import load_16k


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure Whisper tiny.en error on original LJSpeech dev speech.")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/ljspeech-full/LJSpeech-1.1"))
    parser.add_argument("--cache", type=Path, default=Path("cache/ljspeech-full"))
    parser.add_argument("--fixed", type=Path, default=Path("configs/phase_b_dev_eval.json"))
    parser.add_argument("--word-model-cache", type=Path, default=Path("cache/whisper"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.output.exists():
        parser.error("Use a positive thread count and a new output file")
    torch.set_num_threads(args.threads)
    manifest, fingerprint = load_manifest(args.cache, load_config(Path("configs/openspeech_0.2.0_full.yaml")))
    ids = json.loads(args.fixed.read_text(encoding="utf-8"))["held_out"]
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= set(manifest["splits"]["validation"]):
        parser.error("Expected unique IDs from the dev validation split")
    transcripts = dict(read_metadata(args.dataset))
    for key in ids:
        if key not in transcripts or not (args.dataset / "wavs" / f"{key}.wav").is_file():
            parser.error(f"Dev recording or transcript missing for {key}")
    recognizer = WordRecognizer(args.word_model_cache)
    rows = []
    for key in ids:
        wave = load_16k(args.dataset / "wavs" / f"{key}.wav")
        hypothesis, rate, word_count = recognizer.score(wave, transcripts[key])
        rows.append({"id": key, "hypothesis": hypothesis, "word_count": word_count,
                     "word_edits": round(rate * word_count)})
    count = sum(row["word_count"] for row in rows)
    errors = sum(row["word_edits"] for row in rows)
    report = {"model": f"{MODEL}@{REVISION}", "split": "dev", "cache_manifest_sha256": fingerprint,
              "clips": len(rows), "words": count, "word_edits": errors, "wer": errors / count}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump({**report, "items": rows}, stream, indent=2)
        stream.write("\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
