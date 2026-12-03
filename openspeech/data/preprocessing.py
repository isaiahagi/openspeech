"""Build a complete, versioned cache from local LJSpeech and forced alignments."""

import hashlib
import json
import logging
import random
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from openspeech.audio.features import FEATURE_FRONTEND, FeatureExtractor, load_wave
from openspeech.config import PROJECT_METADATA, Config
from openspeech.data.alignment import aligned_durations
from openspeech.tokenizer import FRONTEND, PAD, SILENCE, EnglishPhonemizer, Vocabulary

LOGGER = logging.getLogger(__name__)


def read_metadata(root: Path, metadata: Path | None = None) -> list[tuple[str, str]]:
    path = metadata or root / "metadata.csv"
    records = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        utterance, _, normalized = line.split("|", maxsplit=2)
        if not re.fullmatch(r"LJ\d+-\d+", utterance) or utterance in records or not normalized.strip():
            raise ValueError(f"Invalid or duplicate LJSpeech metadata: {utterance!r}")
        records[utterance] = normalized
    return sorted(records.items())


def build_cache(root: Path, alignment_root: Path, output: Path, config: Config,
                phonemize: EnglishPhonemizer, metadata: Path | None = None) -> None:
    if output.exists():
        raise FileExistsError(f"Cache already exists: {output}")
    torch.set_num_threads(config.training.cpu_threads)
    extractor = FeatureExtractor(config.audio)
    records = read_metadata(root, metadata)
    wanted = {utterance for utterance, _ in records}
    alignments = {}
    for path in alignment_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() != ".textgrid" or path.stem not in wanted:
            continue
        if path.stem in alignments:
            raise ValueError(f"Multiple TextGrids for {path.stem}")
        alignments[path.stem] = path
    missing = sorted(wanted - alignments.keys())
    if missing:
        raise ValueError(f"{len(missing)} missing TextGrids; first IDs: {', '.join(missing[:5])}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".openspeech-", dir=output.parent) as temporary:
        cache = Path(temporary) / "cache"
        (cache / "features").mkdir(parents=True)
        phones_by_id = {}
        excluded = []
        feature_digest = hashlib.sha256()
        for index, (utterance, text) in enumerate(records, start=1):
            try:
                expected = phonemize(text)
                wave = load_wave(root / "wavs" / f"{utterance}.wav", config.audio.sample_rate)
                frames = len(wave) // config.audio.hop_length
                phones, durations = aligned_durations(
                    alignments[utterance], config.data.phone_tier, expected, len(wave), frames,
                    config.audio,
                )
                if not phones:
                    raise ValueError("No aligned phones")
                if (len(phones) > config.model.max_phonemes or frames > config.model.max_frames
                        or durations.max() > config.model.max_phone_frames):
                    excluded.append(utterance)
                    LOGGER.warning("Excluded %s: exceeds configured phone or frame limits", utterance)
                    continue
                features = extractor(wave)
                if any(len(value) != frames or not np.isfinite(value).all() for value in features.values()):
                    raise ValueError("Non-finite features or feature frame mismatch")
                feature_path = cache / "features" / f"{utterance}.npz"
                np.savez(feature_path, durations=durations, **features)
                feature_digest.update(utterance.encode("ascii"))
                feature_digest.update(hashlib.sha256(feature_path.read_bytes()).digest())
                phones_by_id[utterance] = phones
            except (OSError, ValueError, IndexError, KeyError) as error:
                raise ValueError(f"{utterance}: {error}") from error
            if index % 100 == 0:
                LOGGER.info("Preprocessed %d/%d utterances", index, len(records))

        ids = sorted(phones_by_id)
        if len(ids) < 2:
            raise ValueError("At least two eligible utterances are required")
        random.Random(config.training.seed).shuffle(ids)
        n_validation = max(1, min(len(ids) - 1, round(len(ids) * config.data.validation_fraction)))
        splits = {"train": ids[n_validation:], "validation": ids[:n_validation]}
        inventory = {phone for key in splits["train"] for phone in phones_by_id[key]}
        vocabulary = Vocabulary([PAD, SILENCE, *sorted(inventory - {SILENCE})])
        examples = {}
        for key in ids:
            try:
                examples[key] = vocabulary.encode(phones_by_id[key])
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from error
        manifest = {
            **PROJECT_METADATA,
            "audio": config.to_dict()["audio"],
            "feature_frontend": FEATURE_FRONTEND,
            "text_frontend": FRONTEND,
            "vocabulary": list(vocabulary.symbols),
            "splits": splits,
            "examples": examples,
            "features_sha256": feature_digest.hexdigest(),
            "excluded_length": excluded,
        }
        (cache / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        cache.rename(output)
    LOGGER.info("Cached %d training and %d validation utterances (%d excluded)",
                len(splits["train"]), len(splits["validation"]), len(excluded))
