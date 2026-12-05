"""Per-bin correction of predicted mels toward reference mean and spread.

Gains are limited to 0.75-1.35 and the coefficients are tied to the SHA-256 of
the acoustic checkpoint they were fitted on.
"""

import json
import math
from pathlib import Path

import torch
from torch import Tensor

FORMAT = "openspeech-mel-moments/v1"


class MelMoments:
    def __init__(self, bins: int):
        self.frames = 0
        self.total = torch.zeros(bins, dtype=torch.float64)
        self.squares = torch.zeros_like(self.total)

    def add(self, mel: Tensor) -> None:
        if mel.ndim != 2 or mel.size(0) == 0 or mel.size(1) != self.total.numel() or not torch.isfinite(mel).all():
            raise ValueError("Expected nonempty, finite mel frames with the fitted bin count")
        data = mel.detach().to(device="cpu", dtype=torch.float64)
        self.frames += data.size(0)
        self.total += data.sum(dim=0)
        self.squares += data.square().sum(dim=0)

    def mean_std(self) -> tuple[Tensor, Tensor]:
        if not self.frames:
            raise ValueError("No fitted mel frames")
        mean = self.total / self.frames
        return mean, (self.squares / self.frames - mean.square()).clamp_min(1e-6).sqrt()


def fit_moments(predicted: MelMoments, reference: MelMoments) -> dict:
    if predicted.frames != reference.frames:
        raise ValueError("Prediction and reference frame counts must match")
    center, spread = predicted.mean_std()
    target, target_spread = reference.mean_std()
    return {"center": center.tolist(), "target": target.tolist(),
            "gain": (target_spread / spread).clamp(0.75, 1.35).tolist()}


class MelAdapter:
    def __init__(self, state: dict, bins: int, checkpoint_sha256: str, strength: float):
        if not math.isfinite(strength) or not 0 < strength <= 1:
            raise ValueError("Adapter strength must be in (0, 1]")
        if state.get("format") != FORMAT or state.get("checkpoint_sha256") != checkpoint_sha256:
            raise ValueError("Mel adapter is not compatible with this acoustic checkpoint")
        try:
            self.center, self.target, self.gain = [
                torch.tensor(state[key], dtype=torch.float32) for key in ("center", "target", "gain")
            ]
        except (KeyError, TypeError, RuntimeError) as error:
            raise ValueError("Invalid mel adapter coefficients") from error
        if any(value.shape != (bins,) or not torch.isfinite(value).all()
               for value in (self.center, self.target, self.gain)) or not torch.all(
                   (0.75 - 1e-6 <= self.gain) & (self.gain <= 1.35 + 1e-6)):
            raise ValueError("Invalid mel adapter coefficients")
        self.strength = strength

    @classmethod
    def load(cls, path: Path, bins: int, checkpoint_sha256: str, strength: float) -> "MelAdapter":
        return cls(json.loads(path.read_text(encoding="utf-8")), bins, checkpoint_sha256, strength)

    def __call__(self, mel: Tensor) -> Tensor:
        adjusted = (mel - self.center.to(mel)) * self.gain.to(mel) + self.target.to(mel)
        return torch.lerp(mel, adjusted, self.strength).clamp_min(math.log(1e-5))
