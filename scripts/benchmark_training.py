"""Measure CPU training throughput (target frames per second) for candidate settings.

Runs a few warm-up and timed optimizer updates per setting on real cached clips and
writes JSON. Nothing is checkpointed; the model is re-created for each setting.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from torch.nn.utils import clip_grad_norm_

from openspeech.config import load_config
from openspeech.data.dataset import CachedSpeech, collate_speech, load_manifest
from openspeech.models import OpenSpeech
from openspeech.training.engine import batch_losses
from openspeech.training.losses import total_loss
from openspeech.training.quality import bucket_batches
from scripts.train_quality import WEIGHTS


def run(train_set, lengths, config, threads: int, layout: str, value: int, updates: int) -> dict:
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    model = OpenSpeech(config.model, len(train_set.vocabulary.symbols), config.audio.n_mels)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    if layout == "random":
        rng = np.random.default_rng(0)
        batches = [rng.choice(len(train_set), value, replace=False).tolist() for _ in range(updates + 2)]
    else:
        batches = bucket_batches(lengths, value, 0, 0)[:updates + 2]
    if len(batches) < 3:
        raise ValueError(f"{layout} {value}: need at least 3 batches (2 warm-up, 1 timed), got {len(batches)}")
    timings, frames, padded = [], 0, 0
    process = psutil.Process()
    for step, ids in enumerate(batches):
        items = [train_set[i] for i in ids]
        start = time.perf_counter()
        batch = collate_speech(items)
        optimizer.zero_grad(set_to_none=True)
        loss = total_loss(batch_losses(model, batch, torch.device("cpu"), predicted_prosody=True), WEIGHTS)
        loss.backward()
        clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step >= 2:
            timings.append(time.perf_counter() - start)
            frames += int(batch["durations"].sum())
            padded += batch["mel"].shape[0] * batch["mel"].shape[1]
    memory = process.memory_info()
    return {"threads": threads, "layout": layout, "value": value, "updates": len(timings),
            "seconds_per_update": float(np.mean(timings)), "frames_per_second": frames / sum(timings),
            "padding_fraction": 1 - frames / padded, "mean_clips_per_update": float(np.mean([len(b) for b in batches[2:]])),
            "rss_mib": memory.rss / 1024**2}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/openspeech_0.1.2_quality.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=12)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("--updates must be positive")
    config = load_config(args.config)
    manifest, _ = load_manifest(args.cache, config)
    train_set = CachedSpeech(args.cache, manifest, "train", config)
    lengths = []
    for key in train_set.ids:
        with np.load(args.cache / "features" / f"{key}.npz", allow_pickle=False) as f:
            lengths.append(int(f["durations"].sum()))
    grid = [(6, "random", 2), (8, "random", 2), (6, "random", 4), (6, "bucket", 2000),
            (6, "bucket", 4000), (8, "bucket", 4000), (6, "bucket", 8000), (8, "bucket", 8000)]
    results = []
    for threads, layout, value in grid:
        try:
            result = run(train_set, lengths, config, threads, layout, value, args.updates)
        except ValueError as error:
            parser.error(str(error))
        results.append(result)
        print(json.dumps(result), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"torch": torch.__version__, "results": results}, indent=2) + "\n",
                           encoding="utf-8")


if __name__ == "__main__":
    main()
