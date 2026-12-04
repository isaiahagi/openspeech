"""Write a slim, inference-only copy of a trained OpenSpeech checkpoint.

Drops optimizer and RNG state (about two thirds of the file) and keeps the model
weights, configuration, vocabulary and provenance. The copy loads with the same
loader and produces bit-identical mels; the script verifies this before finishing.
"""

import argparse
from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch

from benchmarks.common import sha256_file
from openspeech.config import AudioConfig, ModelConfig
from openspeech.models import OpenSpeech
from openspeech.tokenizer import Vocabulary
from openspeech.training.checkpoint import load_checkpoint

DROP = ("optimizer", "scheduler", "rng", "cpu_rng", "cuda_rng", "training_ids", "history")


def build(state: dict) -> OpenSpeech:
    audio = AudioConfig(**state["config"]["audio"])
    model = OpenSpeech(ModelConfig(**state["config"]["model"]), len(state["vocabulary"]), audio.n_mels)
    model.load_state_dict(state["model"], strict=True)
    return model.eval()


def inference_state(state: dict, source: Path) -> dict:
    slim = {key: value for key, value in state.items() if key not in (*DROP, "initialized_from")}
    if origin := state.get("initialized_from"):
        slim["initialized_from"] = {key: value for key, value in origin.items() if key != "checkpoint"}
    slim["inference_only"] = True
    slim["exported_from"] = {"sha256": sha256_file(source), "dropped": [key for key in DROP if key in state]}
    return slim


@torch.inference_mode()
def export(source: Path, output: Path, *, overwrite: bool = False) -> None:
    if source.resolve() == output.resolve():
        raise ValueError("Source and export paths must be different")
    if output.exists() and not overwrite:
        raise FileExistsError(output)
    state = load_checkpoint(source)
    slim = inference_state(state, source)
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".pt", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(slim, temporary)
        reloaded = load_checkpoint(temporary)
        ids = torch.tensor([Vocabulary(state["vocabulary"]).encode(state["vocabulary"][1:12])])
        lengths = torch.tensor([ids.shape[1]])
        before = build(state)(ids, lengths)["mel"]
        after = build(reloaded)(ids, lengths)["mel"]
        if not torch.equal(before, after):
            raise ValueError("Exported checkpoint does not reproduce the original output")
        if overwrite:
            temporary.replace(output)
        else:
            link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    try:
        export(args.checkpoint, args.output, overwrite=args.overwrite)
    except (FileExistsError, ValueError) as error:
        parser.error(str(error))
    print(f"{args.output}: {args.output.stat().st_size / 1024**2:.1f} MiB "
          f"(from {args.checkpoint.stat().st_size / 1024**2:.1f} MiB); identical mel output verified")


if __name__ == "__main__":
    main()
