"""Masked acoustic and variance losses."""

import torch
from torch import Tensor
from torch.nn import functional as F


def loss_terms(pred: dict[str, Tensor], batch: dict[str, Tensor]) -> dict[str, tuple[Tensor, Tensor]]:
    frames = ~pred["frame_pad"]
    phones = ~pred["phone_pad"]
    voiced_frames = frames & batch["voiced"]
    mel_difference = (pred["mel"] - batch["mel"]).abs()
    duration_error = (pred["log_duration"] - batch["durations"].float().log1p()).square()
    pitch_error = (pred["log_pitch"] - batch["pitch"]).square()
    energy_error = (pred["log_energy"] - batch["energy"]).square()
    voicing_error = F.binary_cross_entropy_with_logits(
        pred["voiced_logit"], batch["voiced"].float(), reduction="none",
    )
    return {
        "mel": (mel_difference.masked_fill(~frames.unsqueeze(-1), 0).sum(),
                frames.sum() * mel_difference.size(-1)),
        "duration": (duration_error.masked_fill(~phones, 0).sum(), phones.sum()),
        "pitch": (pitch_error.masked_fill(~voiced_frames, 0).sum(), voiced_frames.sum()),
        "energy": (energy_error.masked_fill(~frames, 0).sum(), frames.sum()),
        "voicing": (voicing_error.masked_fill(~frames, 0).sum(), frames.sum()),
    }


def total_loss(terms: dict[str, tuple[Tensor, Tensor]],
               weights: dict[str, float] | None = None) -> Tensor:
    return torch.stack([value / count.clamp_min(1) * (weights[key] if weights is not None else 1)
                        for key, (value, count) in terms.items()]).sum()
