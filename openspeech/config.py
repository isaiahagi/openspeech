"""Shared configuration and checkpoint metadata."""

from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from openspeech import __version__

PROJECT_METADATA = {"project": "OpenSpeech", "version": __version__, "format": 1}
DEFAULT_CONFIG = Path("configs/openspeech_0.1.yaml")


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    win_length: int = 1024
    hop_length: int = 256
    n_mels: int = 80
    fmin: float = 0.0
    fmax: float = 8000.0
    pitch_min: float = 65.0
    pitch_max: float = 450.0
    silence_rms: float = 0.001

    def __post_init__(self):
        if self.sample_rate != 22050:
            raise ValueError("OpenSpeech 0.1 requires 22,050 Hz audio")
        if not 0 < self.hop_length < self.n_fft or not 0 < self.win_length <= self.n_fft:
            raise ValueError("Invalid FFT, hop or window length")
        if (self.n_fft - self.hop_length) % 2 or self.n_fft % 2 or self.n_mels < 1:
            raise ValueError("Use even FFT and hop lengths and a positive mel count")
        if not 0 <= self.fmin < self.fmax <= self.sample_rate / 2:
            raise ValueError("Invalid mel frequency range")
        if not 0 < self.pitch_min < self.pitch_max < self.sample_rate / 2:
            raise ValueError("Invalid pitch frequency range")
        if self.n_fft <= self.sample_rate / self.pitch_min + 1 or not 0 < self.silence_rms < 1:
            raise ValueError("FFT is too short for the pitch floor, or silence RMS is invalid")

    def mel_signature(self) -> dict:
        fields = ("sample_rate", "n_fft", "win_length", "hop_length", "n_mels", "fmin", "fmax")
        return {key: getattr(self, key) for key in fields}


@dataclass(frozen=True)
class ModelConfig:
    hidden: int = 256
    heads: int = 4
    encoder_layers: int = 3
    decoder_layers: int = 3
    ff_hidden: int = 768
    predictor_hidden: int = 192
    dropout: float = 0.1
    max_phonemes: int = 512
    max_frames: int = 1600
    max_phone_frames: int = 200

    def __post_init__(self):
        dimensions = (self.hidden, self.heads, self.encoder_layers, self.decoder_layers,
                      self.ff_hidden, self.predictor_hidden, self.max_phonemes,
                      self.max_frames, self.max_phone_frames)
        if min(dimensions) < 1 or self.hidden % self.heads or self.hidden % 2:
            raise ValueError("Model dimensions must be positive; hidden must be even and divisible by heads")
        if not 0 <= self.dropout < 1 or self.max_phone_frames > self.max_frames:
            raise ValueError("Invalid dropout or phone frame limit")


@dataclass(frozen=True)
class DataConfig:
    validation_fraction: float = 0.02
    phone_tier: str = "phones"

    def __post_init__(self):
        if not 0 < self.validation_fraction < 1 or not self.phone_tier:
            raise ValueError("Provide a phone tier and validation fraction between 0 and 1")


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 1337
    epochs: int = 100
    batch_size: int = 4
    accumulation: int = 4
    workers: int = 0
    cpu_threads: int = 8
    learning_rate: float = 0.0003
    lr_decay: float = 0.99
    grad_clip: float = 1.0
    log_every: int = 20

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.accumulation, self.cpu_threads, self.log_every) < 1:
            raise ValueError("Training counts must be positive")
        if not 0 <= self.seed < 2**32 or self.workers < 0:
            raise ValueError("Invalid seed or worker count")
        if not 0 < self.lr_decay <= 1 or not self.learning_rate > 0 or not self.grad_clip > 0:
            raise ValueError("Invalid learning rate, decay or gradient clipping threshold")


@dataclass(frozen=True)
class Config:
    audio: AudioConfig
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig

    def to_dict(self) -> dict:
        return asdict(self)


def load_config(path: Path) -> Config:
    with path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    sections = {"audio": AudioConfig, "model": ModelConfig, "data": DataConfig, "training": TrainingConfig}
    if not isinstance(values, dict) or values.keys() != sections.keys():
        raise ValueError(f"{path}: expected exactly the sections {', '.join(sections)}")
    parsed = {}
    for name, section in sections.items():
        if not isinstance(values[name], dict):
            raise ValueError(f"{path}: section {name!r} must be a mapping")
        try:
            parsed[name] = section(**values[name])
        except TypeError as error:  # unknown key, or a value of the wrong type
            raise ValueError(f"{path}: invalid {name!r} settings: {error}") from error
    return Config(**parsed)
