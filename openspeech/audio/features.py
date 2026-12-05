"""HiFi-GAN-style log-mel features on an explicitly defined frame grid."""

from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

from openspeech.config import AudioConfig

FEATURE_FRONTEND = "hifigan-slaney-log-magnitude-reflect/v1"


def load_wave(path: Path, sample_rate: int) -> np.ndarray:
    try:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
    except RuntimeError as error:  # soundfile's LibsndfileError; callers handle ValueError per clip
        raise ValueError(f"Cannot read audio {path}: {error}") from error
    wave = samples.mean(axis=1)
    if rate != sample_rate:
        wave = librosa.resample(wave, orig_sr=rate, target_sr=sample_rate)
    if not wave.size or not np.isfinite(wave).all():
        raise ValueError(f"Invalid audio: {path}")
    peak = np.max(np.abs(wave))
    if peak == 0:
        raise ValueError(f"Silent audio: {path}")
    return (wave / peak * 0.95).astype(np.float32, copy=False)


class FeatureExtractor:
    def __init__(self, config: AudioConfig):
        self.config = config
        self.pad = (config.n_fft - config.hop_length) // 2
        self.window = torch.hann_window(config.win_length)
        self.mel_bank = torch.from_numpy(librosa.filters.mel(
            sr=config.sample_rate, n_fft=config.n_fft, n_mels=config.n_mels,
            fmin=config.fmin, fmax=config.fmax, htk=False, norm="slaney",
        ))

    def _padded(self, wave: np.ndarray) -> torch.Tensor:
        if len(wave) <= self.pad or len(wave) < self.config.hop_length:
            raise ValueError("Audio is too short for reflect-padded feature extraction")
        return F.pad(torch.from_numpy(wave)[None, None], (self.pad, self.pad),
                     mode="reflect")[0, 0]

    def _mel(self, padded: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        stft = torch.stft(padded, cfg.n_fft, cfg.hop_length, cfg.win_length,
                          self.window, center=False, return_complex=True)
        magnitude = (stft.real.square() + stft.imag.square() + 1e-9).sqrt()
        return (self.mel_bank @ magnitude).clamp_min(1e-5).log().T.contiguous()

    def mel(self, wave: np.ndarray) -> torch.Tensor:
        return self._mel(self._padded(wave))

    def __call__(self, wave: np.ndarray) -> dict[str, np.ndarray]:
        cfg = self.config
        padded = self._padded(wave)
        frames = padded.unfold(0, cfg.n_fft, cfg.hop_length)
        rms = frames.square().mean(dim=1).sqrt().numpy()
        f0, voiced, _ = librosa.pyin(
            padded.numpy(), fmin=cfg.pitch_min, fmax=cfg.pitch_max, sr=cfg.sample_rate,
            frame_length=cfg.n_fft, hop_length=cfg.hop_length, center=False,
        )
        voiced = voiced & np.isfinite(f0) & (rms >= cfg.silence_rms)
        pitch = np.zeros(len(rms), dtype=np.float32)
        pitch[voiced] = np.log(f0[voiced] / 100.0)
        return {
            "mel": self._mel(padded).numpy(),
            "pitch": pitch,
            "voiced": voiced,
            "energy": np.log(np.maximum(rms, 1e-5)),
        }
