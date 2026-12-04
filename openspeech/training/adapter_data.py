from pathlib import Path

import torch

from openspeech.config import load_config
from openspeech.data.dataset import CachedSpeech, load_manifest
from openspeech.models import OpenSpeech
from openspeech.training.checkpoint import load_checkpoint


def load_adapter_data(checkpoint: Path, cache: Path, config_path: Path):
    config = load_config(config_path)
    manifest, fingerprint = load_manifest(cache, config)
    state = load_checkpoint(checkpoint)
    cfg = config.to_dict()
    if (state.get("cache_manifest_sha256") != fingerprint or state["vocabulary"] != manifest["vocabulary"]
            or any(state["config"][key] != cfg[key] for key in ("model", "audio"))
            or not state.get("training_ids")):
        raise ValueError("Use an original training checkpoint matching the cache, configuration and vocabulary")
    train = CachedSpeech(cache, manifest, "train", config)
    dev = CachedSpeech(cache, manifest, "validation", config)
    training_ids = set(state["training_ids"])
    if not training_ids <= set(train.ids) or training_ids.intersection(dev.ids):
        raise ValueError("Checkpoint training IDs do not respect the original split")
    eligible = [i for i, clip in enumerate(train.ids) if clip in training_ids]
    model = OpenSpeech(config.model, len(state["vocabulary"]), config.audio.n_mels)
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False), train, dev, eligible, fingerprint, state["updates"]


@torch.no_grad()
def aligned_mel_pair(model: OpenSpeech, item: dict) -> tuple[torch.Tensor, torch.Tensor]:
    phones = item["phones"]
    output = model(phones[None], torch.tensor([len(phones)]), durations=item["durations"][None])
    return output["mel"][0], item["mel"]
