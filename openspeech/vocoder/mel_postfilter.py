"""A small time-local network that corrects predicted mels before the vocoder.

It starts as an identity, each value moves by at most 1.25 in log-mel units,
and saved weights are tied to one acoustic checkpoint.
"""

from pathlib import Path

import torch
from torch import Tensor, nn

FORMAT = "openspeech-mel-postfilter/v1"


class MelPostfilter(nn.Module):
    def __init__(self, bins: int):
        super().__init__()
        self.context = nn.Sequential(nn.Conv1d(bins, 48, 5, padding=2), nn.GELU(),
                                     nn.Conv1d(48, 48, 3, padding=1), nn.GELU())
        self.correction = nn.Conv1d(48, bins, 5, padding=2)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, mel: Tensor) -> Tensor:
        residual = self.correction(self.context((mel.T[None] + 5.0) / 3.0))[0].T
        return mel + 1.25 * residual.tanh()

    @classmethod
    def load(cls, path: Path, bins: int, checkpoint_sha256: str) -> "MelPostfilter":
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(state, dict) or state.get("format") != FORMAT or state.get("bins") != bins
                or state.get("checkpoint_sha256") != checkpoint_sha256):
            raise ValueError("Mel postfilter is not compatible with this acoustic checkpoint")
        model = cls(bins)
        try:
            model.load_state_dict(state["model"])
        except (KeyError, TypeError, AttributeError, RuntimeError) as error:
            raise ValueError("Mel postfilter weights are missing or have the wrong shape") from error
        return model.eval().requires_grad_(False)
