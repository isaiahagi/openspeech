import argparse
import json
import random
from pathlib import Path

import torch

from benchmarks.common import sha256_file
from openspeech.audio.features import FEATURE_FRONTEND
from openspeech.training.adapter_data import aligned_mel_pair, load_adapter_data
from openspeech.vocoder.mel_adapter import FORMAT, MelMoments, fit_moments


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a CPU mel adapter using only the acoustic checkpoint's training split.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache/ljspeech-full"))
    parser.add_argument("--config", type=Path, default=Path("configs/openspeech_0.2.0_full.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=256)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.clips < 1 or args.threads < 1 or args.output.exists():
        parser.error("Use positive counts and a new output file")
    torch.set_num_threads(args.threads)
    model, data, _, eligible, fingerprint, updates = load_adapter_data(args.checkpoint, args.cache, args.config)
    if args.clips > len(eligible):
        parser.error("Clip count exceeds the checkpoint's training split")
    chosen = random.Random(args.seed).sample(eligible, args.clips)
    bins = data.config.audio.n_mels
    predicted, reference = MelMoments(bins), MelMoments(bins)
    for index in chosen:
        mel, target = aligned_mel_pair(model, data[index])
        predicted.add(mel)
        reference.add(target)
    record = {
        "format": FORMAT, "feature_frontend": FEATURE_FRONTEND, "checkpoint_sha256": sha256_file(args.checkpoint),
        "updates": updates, "cache_manifest_sha256": fingerprint, "split": "train", "seed": args.seed,
        "clips": len(chosen), "frames": reference.frames, "conditioning": "aligned durations, predicted prosody",
        **fit_moments(predicted, reference),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    print(f"Fitted {bins} bins on {reference.frames:,} frames from {len(chosen)} training clips")


if __name__ == "__main__":
    main()
