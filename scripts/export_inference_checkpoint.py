"""Write a slim, inference-only copy of a trained OpenSpeech checkpoint.

Drops optimizer and RNG state (about two thirds of the file) and keeps the model
weights, configuration, vocabulary and provenance. The copy loads with the same
loader and produces bit-identical mels; the script verifies this before finishing.
"""

import argparse
import hashlib
from pathlib import Path

import torch

from openspeech.config import AudioConfig, ModelConfig
from openspeech.models import OpenSpeech
from openspeech.tokenizer import Vocabulary
from openspeech.training.checkpoint import load_checkpoint

DROP = ("optimizer", "rng")


def build(state: dict) -> OpenSpeech:
    audio = AudioConfig(**state["config"]["audio"])
    model = OpenSpeech(ModelConfig(**state["config"]["model"]), len(state["vocabulary"]), audio.n_mels)
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = load_checkpoint(args.checkpoint)
    slim = {key: value for key, value in state.items() if key not in DROP}
    slim["exported_from"] = {"path": args.checkpoint.as_posix(),
                             "sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                             "dropped": list(DROP)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, args.output)

    reloaded = load_checkpoint(args.output)
    ids = torch.tensor([Vocabulary(state["vocabulary"]).encode(state["vocabulary"][1:12])])
    lengths = torch.tensor([ids.shape[1]])
    before = build(state)(ids, lengths)["mel"]
    after = build(reloaded)(ids, lengths)["mel"]
    if not torch.equal(before, after):
        raise SystemExit("Exported checkpoint does not reproduce the original output")
    print(f"{args.output}: {args.output.stat().st_size / 1024**2:.1f} MiB "
          f"(from {args.checkpoint.stat().st_size / 1024**2:.1f} MiB); identical mel output verified")


if __name__ == "__main__":
    main()
