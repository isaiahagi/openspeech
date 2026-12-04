"""Mini-batch acoustic training on CPU or CUDA."""

import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter

from openspeech.config import Config
from openspeech.data.dataset import CachedSpeech, collate_speech, load_manifest
from openspeech.models import OpenSpeech
from openspeech.training.checkpoint import load_checkpoint, save_checkpoint
from openspeech.training.losses import loss_terms, total_loss

LOGGER = logging.getLogger(__name__)


def batch_losses(model: OpenSpeech, batch: dict[str, Tensor],
                 device: torch.device, *, predicted_prosody: bool = False) -> dict[str, tuple[Tensor, Tensor]]:
    batch = {key: value.to(device) for key, value in batch.items()}
    prosody = {} if predicted_prosody else {key: batch[key] for key in ("pitch", "voiced", "energy")}
    prediction = model(batch["phones"], batch["phone_lengths"], durations=batch["durations"],
                       detach_conditioning=predicted_prosody, **prosody)
    return loss_terms(prediction, batch)


@torch.inference_mode()
def validate(model: OpenSpeech, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for batch in loader:
        for key, (value, count) in batch_losses(model, batch, device).items():
            sums[key] = sums.get(key, 0.0) + value.item()
            counts[key] = counts.get(key, 0) + int(count.item())
    averages = {key: value / max(1, counts[key]) for key, value in sums.items()}
    return {**averages, "total": sum(averages.values())}


def train(config: Config, cache: Path, output: Path, log_dir: Path,
          device: torch.device, resume: Path | None) -> None:
    cfg = config.training
    if resume is None and (output.exists() or log_dir.exists()):
        raise FileExistsError("Fresh runs need unused checkpoint and TensorBoard paths")
    torch.set_num_threads(cfg.cpu_threads)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cudnn.benchmark = False

    manifest, manifest_hash = load_manifest(cache, config)
    train_set = CachedSpeech(cache, manifest, "train", config)
    validation_set = CachedSpeech(cache, manifest, "validation", config)
    symbols = list(train_set.vocabulary.symbols)
    model = OpenSpeech(config.model, len(symbols), config.audio.n_mels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg.lr_decay)
    train_rng = torch.Generator()
    loader_options = {"batch_size": cfg.batch_size, "num_workers": cfg.workers,
                      "collate_fn": collate_speech, "persistent_workers": cfg.workers > 0}
    train_loader = DataLoader(train_set, sampler=RandomSampler(train_set, generator=train_rng),
                              generator=torch.Generator().manual_seed(cfg.seed), **loader_options)
    validation_loader = DataLoader(validation_set, generator=torch.Generator().manual_seed(cfg.seed),
                                   **loader_options)

    signature = config.to_dict()
    del signature["training"]["epochs"]  # Allow extending an existing run.
    provenance = {"config": signature, "vocabulary": symbols, "cache_manifest_sha256": manifest_hash,
                  "device_type": device.type}
    first_epoch = 1
    updates = 0
    if resume is not None:
        state = load_checkpoint(resume)
        if state.get("inference_only"):
            raise ValueError("Resume needs the original training checkpoint, not an inference export")
        if state.get("kind") in {"overfit", "quality"}:
            raise ValueError("Resume step-based training with its original command, not the epoch trainer")
        if any(state.get(key) != value for key, value in provenance.items()):
            raise ValueError("Resume requires matching config, vocabulary, cache and device type")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        first_epoch = state["epoch"] + 1
        updates = state["updates"]
        del state
    if first_epoch > cfg.epochs:
        raise ValueError("No epochs remaining; increase training.epochs to extend the run")

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    LOGGER.info("Training from epoch %d on %s with %s parameters", first_epoch, device,
                f"{parameter_count:,}")
    with SummaryWriter(str(log_dir), purge_step=updates + 1 if resume is not None else None) as writer:
        for epoch in range(first_epoch, cfg.epochs + 1):
            train_rng.manual_seed(cfg.seed + epoch)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running = 0.0
            for index, batch in enumerate(train_loader):
                loss = total_loss(batch_losses(model, batch, device))
                group_start = index - index % cfg.accumulation
                group_size = min(cfg.accumulation, len(train_loader) - group_start)
                (loss / group_size).backward()
                running += loss.detach().item() / group_size
                if index - group_start + 1 == group_size:
                    clip_grad_norm_(model.parameters(), cfg.grad_clip, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    updates += 1
                    writer.add_scalar("train/total", running, updates)
                    if updates % cfg.log_every == 0:
                        LOGGER.info("Epoch %d | update %d | loss %.4f", epoch, updates, running)
                    running = 0.0

            metrics = validate(model, validation_loader, device)
            for key, value in metrics.items():
                writer.add_scalar(f"validation/{key}", value, updates)
            writer.add_scalar("train/learning_rate", optimizer.param_groups[0]["lr"], updates)
            LOGGER.info("Epoch %d validation: %s", epoch,
                        ", ".join(f"{key}={value:.4f}" for key, value in metrics.items()))
            scheduler.step()
            save_checkpoint(output, {
                **provenance, "epoch": epoch, "updates": updates, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            })
            writer.flush()
