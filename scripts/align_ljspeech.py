"""Align local LJSpeech audio to its eSpeak phones with pinned wav2vec2 emissions."""

import argparse
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from openspeech.audio.features import load_wave
from openspeech.config import DEFAULT_CONFIG, load_config
from openspeech.data.alignment import aligned_durations
from openspeech.data.ctc import CTCAligner, MODEL_ID, MODEL_REVISION, write_textgrid
from openspeech.data.preprocessing import read_metadata
from openspeech.tokenizer import EnglishPhonemizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model-cache", type=Path, default=Path("cache/ctc"))
    parser.add_argument("--max-phone-error", type=float, default=0.35)
    parser.add_argument("--cpu-threads", type=int, choices=range(1, 9))
    parser.add_argument("--reuse", type=Path, help="Reuse decisions from a compatible alignment report")
    parser.add_argument("--espeak-library")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Alignment output path already exists")
    if not 0 < args.max_phone_error <= 1:
        parser.error("--max-phone-error must be greater than 0 and at most 1")
    config = load_config(args.config)
    torch.set_num_threads(args.cpu_threads or config.training.cpu_threads)
    metadata = args.dataset / "metadata.csv"
    records = read_metadata(args.dataset)
    rows = {row.split("|", 1)[0]: row for row in metadata.read_text(encoding="utf-8-sig").splitlines()
            if row.strip()}
    phonemize = EnglishPhonemizer(args.espeak_library)
    settings = {"model": MODEL_ID, "revision": MODEL_REVISION, "max_phone_error": args.max_phone_error}
    prior = {}
    if args.reuse:
        prior = json.loads((args.reuse / "report.json").read_text(encoding="utf-8"))
        if any(prior.get(key) != value for key, value in settings.items()):
            parser.error("Reused alignments must use the same backend revision and confidence gate")
    decided = prior.get("accepted", {}).keys() | prior.get("rejected", {}).keys()
    aligner = CTCAligner(args.model_cache) if any(key not in decided for key, _ in records) else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    accepted, rejected = {}, {}
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        output = Path(temporary) / "alignments"
        output.mkdir()
        for utterance, text in records:
            path = output / f"{utterance}.TextGrid"
            if utterance in prior.get("rejected", {}):
                rejected[utterance] = prior["rejected"][utterance]
                continue
            try:
                wave = load_wave(args.dataset / "wavs" / f"{utterance}.wav", config.audio.sample_rate)
                phones = phonemize(text)
                reused = prior.get("accepted", {}).get(utterance)
                if reused is not None:
                    shutil.copyfile(args.reuse / path.name, path)
                    details = reused.copy()
                else:
                    intervals, error, confidence = aligner.align(
                        wave, config.audio.sample_rate, phones, args.max_phone_error,
                    )
                    write_textgrid(path, intervals, len(wave) / config.audio.sample_rate, config.data.phone_tier)
                    details = {"greedy_phone_error": error, "mean_phone_peak": confidence}
                frame_count = len(wave) // config.audio.hop_length
                aligned_durations(path, config.data.phone_tier, phones, len(wave), frame_count,
                                  config.audio)
            except (OSError, ValueError) as failure:
                path.unlink(missing_ok=True)
                rejected[utterance] = str(failure)
                print(f"{utterance} rejected: {ascii(str(failure))}", flush=True)
            else:
                accepted[utterance] = {**details, "frames": frame_count}
                if reused is None:
                    print(f"{utterance} aligned: {error:.1%} greedy phone error", flush=True)
        report = {**settings, "accepted": accepted, "rejected": rejected}
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
        (output / "accepted.csv").write_text("".join(rows[key] + "\n" for key in accepted),
                                              encoding="utf-8")
        output.rename(args.output)
    print(f"Accepted {len(accepted)}/{len(records)} alignments; review {args.output / 'report.json'}")
    if len(accepted) < 2:
        parser.exit(1, "Too few valid alignments for training and validation.\n")


if __name__ == "__main__":
    main()
