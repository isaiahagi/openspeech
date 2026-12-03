"""Target-centered initialization and deterministic step batches."""

import math

import torch


@torch.no_grad()
def initialize_heads(model, examples) -> dict:
    """Start output heads near train-only target means without changing scale or parameter count."""
    duration_sum = pitch_sum = energy_sum = 0.0
    phone_count = voiced_count = frame_count = 0
    mel_sum = torch.zeros(model.mel_projection.out_features, dtype=torch.float64)
    for item in examples:
        duration_sum += item["durations"].float().log1p().sum().item()
        pitch_sum += item["pitch"][item["voiced"]].sum().item()
        energy_sum += item["energy"].sum().item()
        mel_sum += item["mel"].sum(0, dtype=torch.float64)
        phone_count += len(item["phones"])
        voiced_count += int(item["voiced"].sum())
        frame_count += len(item["mel"])
    if not phone_count or not 0 < voiced_count < frame_count:
        raise ValueError("Initialization requires phone targets and both voiced and unvoiced frames")
    targets = {
        "log_duration": duration_sum / phone_count,
        "log_f0": pitch_sum / voiced_count,
        "log_rms": energy_sum / frame_count,
        "voiced_fraction": voiced_count / frame_count,
    }
    for layer in (model.duration.output, model.pitch.output, model.energy.output, model.mel_projection):
        layer.weight.mul_(0.1)
    model.duration.output.bias.fill_(targets["log_duration"])
    model.pitch.output.bias[0] = targets["log_f0"]
    model.pitch.output.bias[1] = math.log(voiced_count / (frame_count - voiced_count))
    model.energy.output.bias.fill_(targets["log_rms"])
    model.mel_projection.bias.copy_(mel_sum / frame_count)
    return targets


def update_indices(size: int, group_size: int, seed: int, start_update: int):
    """Repeat seeded shuffled epochs; resuming at an update restores the exact ordering."""
    updates_per_epoch = math.ceil(size / group_size)
    epoch, offset = divmod(start_update, updates_per_epoch)
    while True:
        order = torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch)).tolist()
        for start in range(offset * group_size, size, group_size):
            yield order[start:start + group_size]
        epoch += 1
        offset = 0
