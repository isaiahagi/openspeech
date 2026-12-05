"""Preprocess local LJSpeech audio and aligned TextGrids."""

import argparse
import logging
from pathlib import Path

from openspeech.config import DEFAULT_CONFIG, load_config
from openspeech.data.preprocessing import build_cache
from openspeech.tokenizer import EnglishPhonemizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--alignments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, help="Explicit accepted subset of metadata.csv")
    parser.add_argument("--validation-ids", type=Path, help="Keep these WAV stems out of training (one per line)")
    parser.add_argument("--reuse-features", type=Path,
                        help="Feature directory from an interrupted run with identical audio and frontend settings")
    parser.add_argument("--espeak-library")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        reserved = set(args.validation_ids.read_text(encoding="utf-8-sig").split()) if args.validation_ids else None
        build_cache(args.dataset, args.alignments, args.output, load_config(args.config),
                    EnglishPhonemizer(args.espeak_library), args.metadata, reserved, args.reuse_features)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
