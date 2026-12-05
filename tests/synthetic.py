"""A tiny model configuration and feature cache, so training paths run in seconds."""

import json
from pathlib import Path

import numpy as np

from openspeech.audio.features import FEATURE_FRONTEND
from openspeech.config import PROJECT_METADATA, AudioConfig, Config, DataConfig, ModelConfig, TrainingConfig
from openspeech.tokenizer import FRONTEND

VOCABULARY = ["<pad>", "<sil>", "a", "b"]


def tiny_config(**training) -> Config:
    settings = {"epochs": 2, "batch_size": 2, "accumulation": 2, "cpu_threads": 1} | training
    model = ModelConfig(hidden=16, heads=2, encoder_layers=1, decoder_layers=1, ff_hidden=32,
                        predictor_hidden=16, max_phonemes=16, max_frames=64, max_phone_frames=16)
    return Config(AudioConfig(), model, DataConfig(), TrainingConfig(**settings))


def write_cache(root: Path, config: Config, clips: int = 6) -> dict:
    """Write seeded random features; the last two clips form the validation split."""
    rng = np.random.default_rng(0)
    (root / "features").mkdir(parents=True)
    examples = {}
    for index in range(clips):
        key = f"LJ001-{index + 1:04}"
        examples[key] = [1, 2, 3, 1]
        durations = np.array([2, 3, 2 + index % 3, 2], dtype=np.int64)
        frames = int(durations.sum())
        voiced = np.arange(frames) % 3 != 0
        np.savez(root / "features" / f"{key}.npz", durations=durations, voiced=voiced,
                 mel=rng.normal(-5, 1, (frames, config.audio.n_mels)).astype(np.float32),
                 pitch=(rng.normal(0.7, 0.1, frames) * voiced).astype(np.float32),
                 energy=rng.normal(-3, 0.5, frames).astype(np.float32))
    ids = list(examples)
    manifest = {**PROJECT_METADATA, "audio": config.to_dict()["audio"], "feature_frontend": FEATURE_FRONTEND,
                "text_frontend": FRONTEND, "vocabulary": VOCABULARY,
                "splits": {"train": ids[:-2], "validation": ids[-2:]}, "examples": examples}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest
