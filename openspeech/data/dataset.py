"""On-demand loading and batch padding for preprocessed utterances."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from openspeech.audio.features import FEATURE_FRONTEND
from openspeech.config import PROJECT_METADATA, Config
from openspeech.tokenizer import FRONTEND, Vocabulary


def load_manifest(root: Path, config: Config) -> tuple[dict, str]:
    payload = (root / "manifest.json").read_bytes()
    manifest = json.loads(payload)
    if not isinstance(manifest, dict):
        raise ValueError("Cache manifest must be a JSON object")
    expected = {**PROJECT_METADATA, "audio": config.to_dict()["audio"],
                "feature_frontend": FEATURE_FRONTEND, "text_frontend": FRONTEND}
    if (manifest.get("version") not in {"0.1.0", "0.1.1", "0.1.2", PROJECT_METADATA["version"]}
            or any(manifest.get(key) != value for key, value in expected.items() if key != "version")):
        raise ValueError("Cache metadata does not match this OpenSpeech audio configuration")
    splits = manifest.get("splits")
    if (not isinstance(splits, dict) or not isinstance(manifest.get("examples"), dict)
            or not isinstance(manifest.get("vocabulary"), list)
            or not all(isinstance(splits.get(name), list) for name in ("train", "validation"))):
        raise ValueError("Cache manifest is missing its splits, examples or vocabulary")
    train, validation = splits["train"], splits["validation"]
    ids = train + validation
    if (not train or not validation or len(set(ids)) != len(ids)
            or set(ids) != manifest["examples"].keys()
            or not all(re.fullmatch(r"LJ\d+-\d+", key) for key in ids)):
        raise ValueError("Invalid cache split or utterance IDs")
    return manifest, hashlib.sha256(payload).hexdigest()


class CachedSpeech(Dataset):
    def __init__(self, root: Path, manifest: dict, split: str, config: Config):
        self.root = root
        self.ids = manifest["splits"][split]
        self.examples = manifest["examples"]
        self.vocabulary = Vocabulary(manifest["vocabulary"])
        self.config = config

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        key = self.ids[index]
        phones = torch.tensor(self.examples[key], dtype=torch.long)
        with np.load(self.root / "features" / f"{key}.npz", allow_pickle=False) as features:
            item = {name: torch.from_numpy(features[name])
                    for name in ("durations", "mel", "pitch", "energy", "voiced")}
        frames = len(item["mel"])
        durations = item["durations"]
        limits = self.config.model
        if (phones.ndim != 1 or not 0 < phones.numel() <= limits.max_phonemes
                or phones.min() <= 0 or phones.max() >= len(self.vocabulary.symbols)
                or durations.shape != phones.shape or durations.dtype != torch.long
                or durations.min() < 0 or durations.max() > limits.max_phone_frames
                or not 0 < frames <= limits.max_frames or durations.sum() != frames
                or item["mel"].shape != (frames, self.config.audio.n_mels)
                or any(item[name].shape != (frames,) for name in ("pitch", "energy", "voiced"))):
            raise ValueError(f"{key}: cached data does not meet the configured model limits or shapes")
        return {"phones": phones, **item}


def collate_speech(items: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    batch = {key: pad_sequence([item[key] for item in items], batch_first=True)
             for key in items[0]}
    batch["phone_lengths"] = torch.tensor([len(item["phones"]) for item in items])
    return batch
