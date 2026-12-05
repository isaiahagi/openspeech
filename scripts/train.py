"""Train the OpenSpeech acoustic model from a local preprocessed cache."""

import argparse
import logging
from pathlib import Path

import torch

from openspeech.config import DEFAULT_CONFIG, load_config
from openspeech.training.engine import train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=Path("checkpoints/latest.pt"))
    parser.add_argument("--log-dir", type=Path, default=Path("runs/openspeech_0.1"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable in the current PyTorch installation")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        config = load_config(args.config)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    try:
        train(config, args.cache, args.output, args.log_dir, torch.device(args.device), args.resume)
    except (FileExistsError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
