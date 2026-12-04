import argparse
import json
import random
from pathlib import Path

import torch

from benchmarks.common import sha256_file
from openspeech.audio.features import FEATURE_FRONTEND
from openspeech.config import load_config
from openspeech.data.dataset import CachedSpeech, load_manifest
from openspeech.models import OpenSpeech
from openspeech.training.checkpoint import load_checkpoint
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
    config = load_config(args.config)
    manifest, fingerprint = load_manifest(args.cache, config)
    state = load_checkpoint(args.checkpoint)
    cfg = config.to_dict()
    if (state.get("cache_manifest_sha256") != fingerprint or state["vocabulary"] != manifest["vocabulary"]
            or any(state["config"][key] != cfg[key] for key in ("model", "audio"))
            or not state.get("training_ids")):
        parser.error("Use an original training checkpoint matching the cache, configuration and vocabulary")
    data = CachedSpeech(args.cache, manifest, "train", config)
    train_ids = set(state["training_ids"])
    eligible = [i for i, clip in enumerate(data.ids) if clip in train_ids]
    if args.clips > len(eligible):
        parser.error("Clip count exceeds the checkpoint's training split")
    chosen = random.Random(args.seed).sample(eligible, args.clips)
    bins = config.audio.n_mels
    model = OpenSpeech(config.model, len(state["vocabulary"]), bins)
    model.load_state_dict(state["model"])
    model.eval()
    updates = state.get("updates")
    del state
    predicted, reference = MelMoments(bins), MelMoments(bins)
    for index in chosen:
        item = data[index]
        phones = item["phones"]
        output = model(phones[None], torch.tensor([len(phones)]), durations=item["durations"][None])
        predicted.add(output["mel"][0])
        reference.add(item["mel"])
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
