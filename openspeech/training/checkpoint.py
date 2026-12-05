"""Atomic epoch checkpoints and provenance checks."""

import os
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from openspeech.audio.features import FEATURE_FRONTEND
from openspeech.config import PROJECT_METADATA
from openspeech.tokenizer import FRONTEND

CHECKPOINT_METADATA = {**PROJECT_METADATA, "feature_frontend": FEATURE_FRONTEND,
                       "text_frontend": FRONTEND}


def save_checkpoint(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save({**state, **CHECKPOINT_METADATA}, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(path: Path) -> dict:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError) as error:
        raise ValueError(f"{path.name} is damaged or is not a checkpoint file") from error
    if not isinstance(state, dict) or state.get("version") not in {"0.1.0", "0.1.1", "0.1.2", PROJECT_METADATA["version"]}:
        raise ValueError("Not a compatible OpenSpeech checkpoint")
    if any(state.get(key) != value for key, value in CHECKPOINT_METADATA.items() if key != "version"):
        raise ValueError("Not a compatible OpenSpeech checkpoint")
    if state.get("kind") in {"overfit", "quality"}:
        if state.get("updates", 0) < 1:
            raise ValueError("Checkpoint does not contain a completed optimizer update")
    elif state.get("epoch", 0) < 1:
        raise ValueError("Checkpoint does not contain a completed training epoch")
    return state
