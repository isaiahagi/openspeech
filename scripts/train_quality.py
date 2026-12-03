"""Bounded, resumable CPU training for the OpenSpeech speech-quality pilot."""

import argparse
import json
import math
import random
from pathlib import Path
from time import perf_counter

import psutil
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Subset

from openspeech.config import load_config
from openspeech.data.dataset import CachedSpeech, collate_speech, load_manifest
from openspeech.models import OpenSpeech
from openspeech.training.checkpoint import load_checkpoint, save_checkpoint
from openspeech.training.engine import batch_losses, validate
from openspeech.training.losses import total_loss
from openspeech.training.quality import initialize_heads, update_indices

WEIGHTS = {"mel": 1.0, "duration": 0.2, "pitch": 0.2, "energy": 0.2, "voicing": 0.2}
WARMUP = 40
MIB = 1024**2


def train(args: argparse.Namespace) -> None:
    config = load_config(args.config)
    cfg = config.training
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(cfg.cpu_threads)
    device = torch.device("cpu")
    manifest, cache_hash = load_manifest(args.cache, config)
    train_set = CachedSpeech(args.cache, manifest, "train", config)
    val_set = CachedSpeech(args.cache, manifest, "validation", config)
    size = args.clips if args.clips is not None else len(train_set)
    if not 1 <= size <= len(train_set):
        raise ValueError("Clip count exceeds the available training split")
    vocabulary = list(train_set.vocabulary.symbols)
    model = OpenSpeech(config.model, len(vocabulary), config.audio.n_mels).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    provenance = {"config": config.to_dict(), "vocabulary": vocabulary,
                  "cache_manifest_sha256": cache_hash, "training_ids": train_set.ids[:size],
                  "schedule": {"warmup": WARMUP, "losses": WEIGHTS, "prosody_ramp": 200}}
    train_subset = Subset(train_set, range(size))
    eval_set = val_set if args.clips is None else train_subset
    eval_loader = DataLoader(eval_set, batch_size=cfg.batch_size, collate_fn=collate_speech)
    history = []
    current = 0
    process = psutil.Process()
    started = perf_counter()
    if args.resume:
        state = load_checkpoint(args.resume)
        if state.get("kind") != "quality" or any(state.get(k) != v for k, v in provenance.items()):
            raise ValueError("Resume requires the original cache, clip list, vocabulary and training configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        current, history, means = state["updates"], state["history"], state["target_means"]
        del state
    else:
        means = initialize_heads(model, train_subset)
        history.append({"updates": 0, "losses": validate(model, eval_loader, device)})
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}; initial {history[0]}", flush=True)
    if current >= args.steps:
        raise ValueError("--steps must exceed the checkpoint's completed updates")
    args.output.mkdir(parents=True, exist_ok=args.resume is not None)

    def checkpoint() -> None:
        path = args.output / f"step-{current:05}.pt"
        if path.exists():
            raise FileExistsError(f"Use a new output directory to avoid overwriting {path}")
        save_checkpoint(path, {**provenance, "kind": "quality", "updates": current,
                               "target_means": means, "model": model.state_dict(),
                               "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(),
                               "history": history})
        print(f"Saved {path}", flush=True)

    indices = update_indices(size, cfg.batch_size * cfg.accumulation, cfg.seed, current)
    norms = []
    seconds = 0.0
    high_gradient_streak = 0
    best_mel = min(point["losses"]["mel"] for point in history)
    stop_reason = "target reached"
    model.train()
    while current < args.steps:
        memory = process.memory_info()
        available = psutil.virtual_memory().available
        if perf_counter() - started >= args.max_seconds:
            stop_reason = "session time limit"
        elif available < 640 * MIB:
            stop_reason = f"system RAM pressure ({available / MIB:.0f} MiB available)"
        elif memory.rss > 2500 * MIB:
            stop_reason = f"training process RAM limit ({memory.rss / MIB:.0f} MiB RSS)"
        if stop_reason != "target reached":
            print(f"Stopped: {stop_reason}", flush=True)
            break
        start = perf_counter()
        group = next(indices)
        batches = [group[i:i + cfg.batch_size] for i in range(0, len(group), cfg.batch_size)]
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = cfg.learning_rate * min(1, 0.1 + 0.9 * (current + 1) / WARMUP)
        random_step = random.Random(cfg.seed + current)
        for batch_ids in batches:
            batch = collate_speech([train_set[index] for index in batch_ids])
            use_prediction = random_step.random() < 0.8 * min(1, current / 200)
            loss = total_loss(batch_losses(model, batch, device, predicted_prosody=use_prediction), WEIGHTS)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss before update {current + 1}; prior checkpoints retained")
            (loss / len(batches)).backward()
        norm = clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True).item()
        high_gradient_streak = high_gradient_streak + 1 if norm > 100 else 0
        if high_gradient_streak >= 3:
            raise FloatingPointError(f"Sustained gradient norm >100 at update {current + 1}")
        optimizer.step()
        current += 1
        norms.append(norm)
        seconds += perf_counter() - start
        if current % args.interval == 0 or current in args.milestones or current == args.steps:
            losses = validate(model, eval_loader, device)
            if not all(math.isfinite(value) for value in losses.values()):
                raise FloatingPointError("Non-finite evaluation losses")
            history.append({"updates": current, "losses": losses})
            if losses["mel"] > best_mel * 1.25:
                stop_reason = "evaluation mel regression over 25%"
                print(f"Stopped before checkpointing a >25% evaluation mel regression: {losses}", flush=True)
                break
            best_mel = min(best_mel, losses["mel"])
            checkpoint()
            print(f"Update {current} | losses {losses} | last gradient {norm:.3f}", flush=True)
            model.train()
    if norms and (current not in {point["updates"] for point in history}):
        checkpoint()
    memory = process.memory_info()
    summary = {"updates": current, "session_updates": len(norms), "stop_reason": stop_reason,
               "train_seconds": seconds,
               "wall_seconds": perf_counter() - started,
               "seconds_per_update": seconds / len(norms) if norms else None,
               "peak_working_set_mib": getattr(memory, "peak_wset", memory.rss) / MIB,
               "norm_min": min(norms, default=None), "norm_max": max(norms, default=None),
               "clipped_updates": sum(n > cfg.grad_clip for n in norms), "history": history,
               "target_means": means, "training_frames": sum(len(item["mel"]) for item in train_subset)}
    text = json.dumps(summary, indent=2) + "\n"
    (args.output / f"session-{current:05}.json").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/openspeech_0.1.2_quality.yaml"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", type=int)
    parser.add_argument("--steps", type=int, required=True, choices=range(1, 10001), metavar="1..10000")
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--milestones", type=int, nargs="*", default=[])
    parser.add_argument("--max-seconds", type=int, default=7100, choices=range(1, 7101), metavar="1..7100")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.interval < 1 or (args.clips is not None and not 1 <= args.clips <= 20):
        parser.error("Use a positive checkpoint interval and at most 20 clips for diagnostic training")
    train(args)


if __name__ == "__main__":
    main()
