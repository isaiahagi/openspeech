import argparse
import copy
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from benchmarks.common import sha256_file
from openspeech.training.adapter_data import aligned_mel_pair, load_adapter_data
from openspeech.vocoder.mel_postfilter import FORMAT, MelPostfilter


@torch.no_grad()
def mae(pairs, model=None) -> float:
    total, count = 0.0, 0
    for mel, target in pairs:
        total += F.l1_loss(mel if model is None else model(mel), target, reduction="sum").item()
        count += target.numel()
    return total / count


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a compact time-local mel correction on frozen acoustic outputs.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("cache/ljspeech-full"))
    parser.add_argument("--config", type=Path, default=Path("configs/openspeech_0.2.0_full.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", type=int, default=256)
    parser.add_argument("--dev-clips", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if (not 1 <= args.clips <= 512 or not 1 <= args.dev_clips <= 64 or not 1 <= args.epochs <= 20
            or args.threads < 1 or args.output.exists()):
        parser.error("Use at most 512 training clips, 64 dev clips and 20 epochs, and a new output path")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    acoustic, train, dev, eligible, fingerprint, updates = load_adapter_data(args.checkpoint, args.cache, args.config)
    if args.clips > len(eligible) or args.dev_clips > len(dev):
        parser.error("Clip counts exceed the selected splits")
    train_indices = rng.sample(eligible, args.clips)
    dev_indices = rng.sample(range(len(dev)), args.dev_clips)
    training = [aligned_mel_pair(acoustic, train[index]) for index in train_indices]
    validation = [aligned_mel_pair(acoustic, dev[index]) for index in dev_indices]
    del acoustic
    bins = train.config.audio.n_mels
    postfilter = MelPostfilter(bins)
    optimizer = torch.optim.AdamW(postfilter.parameters(), lr=0.001)
    baseline = mae(validation)
    best = (float("inf"), None)
    history = []
    print(f"Unadapted dev mel MAE: {baseline:.5f}", flush=True)
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(training)))
        rng.shuffle(order)
        postfilter.train()
        for index in order:
            mel, target = training[index]
            corrected = postfilter(mel)
            loss = F.l1_loss(corrected, target) + 0.05 * F.l1_loss(corrected, mel)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(postfilter.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        metric = mae(validation, postfilter.eval())
        history.append({"epoch": epoch, "dev_mae": metric})
        print(f"Epoch {epoch}: dev mel MAE {metric:.5f}", flush=True)
        if metric < best[0]:
            best = (metric, copy.deepcopy(postfilter.state_dict()))
    if best[1] is None:
        raise RuntimeError("No finite validation result")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save({
            "format": FORMAT, "bins": bins, "model": best[1], "seed": args.seed, "acoustic_updates": updates,
            "checkpoint_sha256": sha256_file(args.checkpoint), "cache_manifest_sha256": fingerprint,
            "baseline_dev_mae": baseline, "dev_mae": best[0], "history": history,
            "training_ids": [train.ids[i] for i in train_indices], "dev_ids": [dev.ids[i] for i in dev_indices],
            "conditioning": "aligned durations, predicted prosody",
        }, stream)
    print(f"Saved {args.output}; dev mel MAE {baseline:.5f} -> {best[0]:.5f}")


if __name__ == "__main__":
    main()
