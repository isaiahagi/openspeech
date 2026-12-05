"""Bounded, resumable CPU training for OpenSpeech quality experiments.

Defaults reproduce the 0.1.2 pilot schedule exactly (so its checkpoints resume).
Full-corpus runs opt in to length-bucketed batches (--batch-frames), a cosine
learning-rate schedule (--lr-schedule cosine) and a validated warm start from an
earlier checkpoint on a different vocabulary (--init-from).
"""

import argparse
import json
import math
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, Subset

from openspeech.config import load_config
from openspeech.data.dataset import CachedSpeech, collate_speech, load_manifest
from openspeech.models import OpenSpeech
from openspeech.training.checkpoint import load_checkpoint, save_checkpoint
from openspeech.training.engine import batch_losses, validate
from openspeech.training.losses import total_loss
from openspeech.training.monitor import JsonlLog, MemoryGuard
from openspeech.training.migrate import migrate_state, verify_migration
from openspeech.training.quality import bucket_updates, cosine_lr, initialize_heads, update_indices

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
    schedule = {"warmup": args.warmup, "losses": WEIGHTS, "prosody_ramp": 200}
    if args.batch_frames:
        schedule["batch_frames"] = args.batch_frames
    if args.lr_schedule == "cosine":
        schedule["lr"] = {"kind": "cosine", "total": args.lr_total, "floor": args.lr_floor}
    provenance = {"config": config.to_dict(), "vocabulary": vocabulary,
                  "cache_manifest_sha256": cache_hash, "training_ids": train_set.ids[:size],
                  "schedule": schedule}
    lengths = None
    if args.batch_frames:
        lengths = []
        for key in train_set.ids[:size]:
            with np.load(args.cache / "features" / f"{key}.npz", allow_pickle=False) as features:
                lengths.append(int(features["durations"].sum()))
    train_subset = Subset(train_set, range(size))
    eval_set = val_set if args.clips is None else train_subset
    eval_loader = DataLoader(eval_set, batch_size=cfg.batch_size, collate_fn=collate_speech)
    history = []
    current = 0
    guard = MemoryGuard(args.min_available_mib, 2500, max_wait_seconds=args.pressure_wait)
    started = perf_counter()
    deadline = started + args.max_seconds
    if args.resume:
        state = load_checkpoint(args.resume)
        if state.get("inference_only"):
            raise ValueError("Resume needs the original training checkpoint, not an inference export")
        if state.get("kind") != "quality" or any(state.get(k) != v for k, v in provenance.items()):
            raise ValueError("Resume requires the original cache, clip list, vocabulary and training configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["rng"])
        current, history, means = state["updates"], state["history"], state["target_means"]
        initialized_from = state.get("initialized_from")
        del state
    elif args.init_from:
        source = load_checkpoint(args.init_from)
        missing = [key for key in ("target_means", "updates", "cache_manifest_sha256") if key not in source]
        if missing:
            raise ValueError(f"--init-from needs a step-based training checkpoint; missing {', '.join(missing)}")
        if source["config"]["model"] != config.to_dict()["model"] or source["config"]["audio"] != config.to_dict()["audio"]:
            raise ValueError("Warm start requires the same model and audio configuration")
        migrated, added = migrate_state(source["model"], source["vocabulary"], vocabulary)
        model.load_state_dict(migrated)
        reference = OpenSpeech(config.model, len(source["vocabulary"]), config.audio.n_mels)
        reference.load_state_dict(source["model"])
        verify_migration(reference, model, source["vocabulary"], vocabulary)
        del reference
        means = source["target_means"]
        initialized_from = {"checkpoint": str(args.init_from), "updates": source["updates"],
                            "cache_manifest_sha256": source["cache_manifest_sha256"],
                            "added_symbols": added,
                            "removed_symbols": [s for s in source["vocabulary"] if s not in vocabulary],
                            "migration_check": "bit-identical mel and durations on shared phones"}
        print(f"Warm start from {args.init_from} (update {source['updates']}); new symbols {added}", flush=True)
        del source, migrated
        history.append({"updates": 0, "losses": validate(model, eval_loader, device)})
    else:
        means = initialize_heads(model, train_subset)
        initialized_from = None
        history.append({"updates": 0, "losses": validate(model, eval_loader, device)})
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}; initial {history[0]}", flush=True)
    if current >= args.steps:
        raise ValueError("--steps must exceed the checkpoint's completed updates")
    args.output.mkdir(parents=True, exist_ok=args.resume is not None)
    telemetry = JsonlLog(args.output / "telemetry.jsonl")
    telemetry.write(event="session_start", updates=current, resume=str(args.resume) if args.resume else None,
                    threads=torch.get_num_threads(), **guard.snapshot())
    saved = {current} if args.resume else set()

    def checkpoint() -> None:
        path = args.output / f"step-{current:05}.pt"
        if current in saved:
            return
        if path.exists():
            raise FileExistsError(f"Use a new output directory to avoid overwriting {path}")
        saved.add(current)
        save_checkpoint(path, {**provenance, "kind": "quality", "updates": current,
                               "target_means": means, "model": model.state_dict(),
                               "optimizer": optimizer.state_dict(), "rng": torch.get_rng_state(),
                               "history": history, "initialized_from": initialized_from})
        print(f"Saved {path}", flush=True)
        telemetry.write(event="checkpoint", updates=current, path=str(path))

    if lengths is None:
        indices = update_indices(size, cfg.batch_size * cfg.accumulation, cfg.seed, current)
    else:
        indices = bucket_updates(lengths, args.batch_frames, cfg.accumulation, cfg.seed, current)
    norms = []
    seconds = 0.0
    high_gradient_streak = 0
    best_mel = min(point["losses"]["mel"] for point in history)
    stop_reason = "target reached"
    window: dict[str, float] = {}
    window_updates = 0
    frames_seen = 0
    model.train()
    while current < args.steps:
        if args.stop_file is not None and args.stop_file.exists():
            stop_reason = "stop file requested"
        elif perf_counter() >= deadline:
            stop_reason = "session time limit"
        elif (violation := guard.process_violation()) is not None:
            stop_reason = violation
        elif guard.under_pressure():
            if norms:
                checkpoint()  # Persist progress before waiting, so a hard OOM cannot lose it.
            telemetry.write(event="pressure", updates=current, **guard.snapshot())
            stop_reason = guard.wait_for_recovery(deadline=deadline) or stop_reason
            telemetry.write(event="pressure_end", updates=current, stopped=stop_reason != "target reached",
                            **guard.snapshot())
            model.train()
        if stop_reason != "target reached":
            print(f"Stopped: {stop_reason}", flush=True)
            break
        start = perf_counter()
        group = next(indices)
        if lengths is None:
            batches = [group[i:i + cfg.batch_size] for i in range(0, len(group), cfg.batch_size)]
        else:
            batches = group
        optimizer.zero_grad(set_to_none=True)
        if args.lr_schedule == "cosine":
            optimizer.param_groups[0]["lr"] = cosine_lr(cfg.learning_rate, current, args.warmup,
                                                        args.lr_total, args.lr_floor)
        else:
            optimizer.param_groups[0]["lr"] = cfg.learning_rate * min(1, 0.1 + 0.9 * (current + 1) / args.warmup)
        frames_this_update = 0
        random_step = random.Random(cfg.seed + current)
        for batch_ids in batches:
            batch = collate_speech([train_set[index] for index in batch_ids])
            frames_this_update += int(batch["durations"].sum())
            use_prediction = random_step.random() < 0.8 * min(1, current / 200)
            terms = batch_losses(model, batch, device, predicted_prosody=use_prediction)
            loss = total_loss(terms, WEIGHTS)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss before update {current + 1}; prior checkpoints retained")
            (loss / len(batches)).backward()
            for key, (value, count) in terms.items():
                window[key] = window.get(key, 0.0) + value.item() / max(1, count.item()) / len(batches)
            window["weighted_total"] = window.get("weighted_total", 0.0) + loss.item() / len(batches)
        norm = clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True).item()
        high_gradient_streak = high_gradient_streak + 1 if norm > 100 else 0
        if high_gradient_streak >= 3:
            raise FloatingPointError(f"Sustained gradient norm >100 at update {current + 1}")
        optimizer.step()
        current += 1
        norms.append(norm)
        seconds += perf_counter() - start
        frames_seen += frames_this_update
        window_updates += 1
        if current % args.log_every == 0:
            telemetry.write(event="train", updates=current, lr=optimizer.param_groups[0]["lr"],
                            grad_norm=norm, seconds_per_update=seconds / len(norms),
                            frames_per_second=frames_seen / seconds if seconds else None,
                            losses={k: v / window_updates for k, v in window.items()}, **guard.snapshot())
            window, window_updates = {}, 0
        if current % args.interval == 0 or current in args.milestones or current == args.steps:
            losses = validate(model, eval_loader, device)
            if not all(math.isfinite(value) for value in losses.values()):
                raise FloatingPointError("Non-finite evaluation losses")
            history.append({"updates": current, "losses": losses})
            if losses["mel"] > best_mel * 1.25:
                stop_reason = "evaluation mel regression over 25%"
                print(f"Stopped before checkpointing a >25% evaluation mel regression: {losses}", flush=True)
                break
            if losses["mel"] < best_mel:
                (args.output / "best.json").write_text(json.dumps(
                    {"updates": current, "criterion": "validation mel MAE (reference-conditioned)",
                     "losses": losses}, indent=2) + "\n", encoding="utf-8")
            best_mel = min(best_mel, losses["mel"])
            checkpoint()
            telemetry.write(event="validation", updates=current, losses=losses, **guard.snapshot())
            print(f"Update {current} | losses {losses} | last gradient {norm:.3f}", flush=True)
            model.train()
    if norms and (current not in {point["updates"] for point in history}):
        checkpoint()
    memory = guard.snapshot()
    summary = {"updates": current, "session_updates": len(norms), "stop_reason": stop_reason,
               "train_seconds": seconds,
               "wall_seconds": perf_counter() - started,
               "seconds_per_update": seconds / len(norms) if norms else None,
               "peak_working_set_mib": memory["peak_working_set_mib"],
               "memory_pressure_events": guard.pressure_events,
               "memory_wait_seconds": guard.waited_seconds,
               "min_system_available_mib": guard.min_available_mib,
               "norm_min": min(norms, default=None), "norm_max": max(norms, default=None),
               "clipped_updates": sum(n > cfg.grad_clip for n in norms), "history": history,
               "frames_per_second": frames_seen / seconds if seconds else None,
               "initialized_from": initialized_from, "schedule": schedule,
               "target_means": means,
               "training_frames": sum(lengths) if lengths else sum(len(item["mel"]) for item in train_subset)}
    text = json.dumps(summary, indent=2) + "\n"
    telemetry.write(event="session_end", updates=current, stop_reason=stop_reason, **memory)
    telemetry.close()
    (args.output / f"session-{current:05}.json").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/openspeech_0.1.2_quality.yaml"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips", type=int)
    parser.add_argument("--steps", type=int, required=True, choices=range(1, 100001), metavar="1..100000")
    parser.add_argument("--interval", type=int, default=500)
    parser.add_argument("--milestones", type=int, nargs="*", default=[])
    parser.add_argument("--max-seconds", type=int, default=7100, choices=range(1, 7101), metavar="1..7100")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--batch-frames", type=int, help="Length-bucketed batches with this padded-frame budget")
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="constant")
    parser.add_argument("--lr-total", type=int, default=50000, help="Cosine horizon in updates")
    parser.add_argument("--lr-floor", type=float, default=0.1, help="Final LR as a fraction of the peak")
    parser.add_argument("--init-from", type=Path, help="Warm start (fresh optimizer) from another checkpoint")
    parser.add_argument("--min-available-mib", type=int, default=640,
                        help="System RAM reserve; below it the trainer checkpoints and pauses")
    parser.add_argument("--pressure-wait", type=int, default=900,
                        help="Seconds to wait for the reserve to recover before stopping")
    parser.add_argument("--stop-file", type=Path, help="Stop after the current update and save when this file appears")
    args = parser.parse_args()
    if args.interval < 1 or (args.clips is not None and not 1 <= args.clips <= 20):
        parser.error("Use a positive checkpoint interval and at most 20 clips for diagnostic training")
    if args.log_every < 1 or args.warmup < 1 or (args.batch_frames is not None and args.batch_frames < 1):
        parser.error("--log-every, --warmup and --batch-frames must be positive")
    if args.lr_schedule == "cosine" and (args.lr_total <= args.warmup or not 0 <= args.lr_floor <= 1):
        parser.error("Cosine decay requires --lr-total above --warmup and --lr-floor between 0 and 1")
    if min(args.milestones, default=1) < 1:
        parser.error("--milestones must be positive")
    if args.min_available_mib < 1 or args.pressure_wait < 0:
        parser.error("--min-available-mib must be positive and --pressure-wait cannot be negative")
    if args.stop_file is not None and args.stop_file.exists():
        parser.error("Remove the previous --stop-file before starting")
    if args.resume and args.init_from:
        parser.error("--init-from starts a new run; it cannot be combined with --resume")
    train(args)


if __name__ == "__main__":
    main()
