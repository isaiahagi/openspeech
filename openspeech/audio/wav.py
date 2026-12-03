from pathlib import Path

import soundfile as sf
from torch import Tensor


def write_wav(path: Path, waveform: Tensor, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, waveform.detach().cpu().clamp(-1, 1).numpy(), sample_rate,
             format="WAV", subtype="PCM_16")
