"""Run a bounded CPU overfit benchmark on a small real-speech training split."""

import argparse
import json
from itertools import islice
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

MIB = 1024**2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/openspeech_0.1.1_experiment.yaml"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("checkpoints/overfit_001.pt"))
    parser.add_argument("--clips", type=int, choices=range(10, 21), default=16, metavar="10..20")
    parser.add_argument("--steps", type=int, choices=range(1, 101), default=100, metavar="1..100")
    parser.add_argument("--time-limit", type=int, choices=range(1, 1801), default=1800, metavar="1..1800")
    parser.add_argument("--max-rss-mib", type=int, default=2500)
    args = parser.parse_args()
    if args.output.exists() or args.max_rss_mib <= 0:
        parser.error("Provide an unused output path and a positive memory limit")
    started = perf_counter()
    process = psutil.Process()
    peak_rss = 0
    peak_working_set = 0

    def within_budget() -> None:
        nonlocal peak_rss, peak_working_set
        memory = process.memory_info()
        peak_rss = max(peak_rss, memory.rss)
        peak_working_set = max(peak_working_set, getattr(memory, "peak_wset", memory.rss))
        if (peak_working_set > args.max_rss_mib * MIB
                or psutil.virtual_memory().available < 512 * MIB):
            raise MemoryError(f"Memory guard stopped benchmark (peak working set {peak_working_set / MIB:.1f} MiB)")
        if perf_counter() - started >= args.time_limit:
            raise TimeoutError("Benchmark reached its time limit")

    config = load_config(args.config)
    cfg = config.training
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    device = torch.device("cpu")
    manifest, cache_hash = load_manifest(args.cache, config)
    train_set = CachedSpeech(args.cache, manifest, "train", config)
    if len(train_set) < args.clips:
        parser.error(f"Only {len(train_set)} training clips in cache; need {args.clips}")
    subset = Subset(train_set, range(args.clips))
    ids = train_set.ids[:args.clips]
    options = {"batch_size": cfg.batch_size, "collate_fn": collate_speech, "num_workers": 0}
    rng = torch.Generator().manual_seed(cfg.seed)
    train_loader = DataLoader(subset, shuffle=True, generator=rng, **options)
    eval_loader = DataLoader(subset, **options)
    vocabulary = list(train_set.vocabulary.symbols)
    model = OpenSpeech(config.model, len(vocabulary), config.audio.n_mels).float()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    n_parameters = sum(param.numel() for param in model.parameters() if param.requires_grad)

    def evaluate() -> dict[str, float]:
        def checked_batches():
            for batch in eval_loader:
                within_budget()
                yield batch
        return validate(model, checked_batches(), device)

    within_budget()
    initial = evaluate()
    print(f"{n_parameters:,} trainable parameters; initial train-subset losses {initial}", flush=True)
    model.train()
    batches = iter(train_loader)
    max_norm = 0.0
    min_norm = float("inf")
    clipped = 0
    updates = 0
    training_start = perf_counter()
    for _ in range(args.steps):
        within_budget()
        optimizer.zero_grad(set_to_none=True)
        microbatches = list(islice(batches, cfg.accumulation))
        if not microbatches:
            batches = iter(train_loader)
            microbatches = list(islice(batches, cfg.accumulation))
        for batch in microbatches:
            loss = total_loss(batch_losses(model, batch, device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss after {updates} optimizer updates")
            (loss / len(microbatches)).backward()
            within_budget()
        norm = clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True).item()
        min_norm, max_norm = min(min_norm, norm), max(max_norm, norm)
        clipped += norm > cfg.grad_clip
        optimizer.step()
        updates += 1
        if updates % cfg.log_every == 0:
            print(f"Update {updates}/{args.steps} | loss {loss.item():.4f} | pre-clip grad {norm:.3f}",
                  flush=True)
    train_seconds = perf_counter() - training_start
    within_budget()
    final = evaluate()
    if not all(torch.isfinite(torch.tensor(value)) for value in final.values()):
        raise FloatingPointError("Non-finite final evaluation loss")
    save_checkpoint(args.output, {
        "kind": "overfit", "updates": updates, "model": model.state_dict(),
        "vocabulary": vocabulary, "config": config.to_dict(), "cache_manifest_sha256": cache_hash,
        "training_ids": ids,
    })
    state = load_checkpoint(args.output)
    if any(not torch.equal(value, state["model"][name]) for name, value in model.state_dict().items()):
        raise ValueError("Checkpoint round-trip changed model tensors")
    memory = process.memory_info()
    report = {
        "parameters": n_parameters, "vocabulary_size": len(vocabulary), "ids": ids,
        "updates": updates, "initial": initial, "final": final,
        "train_seconds": train_seconds, "seconds_per_update": train_seconds / updates,
        "wall_seconds": perf_counter() - started,
        "peak_working_set_mib": max(peak_working_set, getattr(memory, "peak_wset", memory.rss)) / MIB,
        "peak_sampled_rss_mib": max(peak_rss, memory.rss) / MIB,
        "gradient_norm_min": min_norm, "gradient_norm_max": max_norm, "clipped_updates": clipped,
        "checkpoint_tensors_equal": True,
    }
    serialized = json.dumps(report, indent=2) + "\n"
    args.output.with_suffix(".json").write_text(serialized, encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
