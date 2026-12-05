"""Build a complete, versioned cache from local LJSpeech and forced alignments."""

import hashlib
import json
import logging
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import torch

from openspeech.audio.features import FEATURE_FRONTEND, FeatureExtractor, load_wave
from openspeech.config import PROJECT_METADATA, Config
from openspeech.data.alignment import aligned_durations
from openspeech.tokenizer import FRONTEND, PAD, SILENCE, EnglishPhonemizer, Vocabulary, normalize_text

LOGGER = logging.getLogger(__name__)


def read_metadata(root: Path, metadata: Path | None = None) -> list[tuple[str, str]]:
    path = metadata or root / "metadata.csv"
    records = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split("|", maxsplit=2)
        if len(fields) != 3:
            raise ValueError(f"{path.name} line {number}: expected 'id|transcript|normalized transcript'")
        utterance, _, normalized = fields
        if not re.fullmatch(r"LJ\d+-\d+", utterance) or utterance in records or not normalized.strip():
            raise ValueError(f"{path.name} line {number}: invalid or duplicate LJSpeech metadata: {utterance!r}")
        records[utterance] = normalized
    return sorted(records.items())


def split_with_phone_coverage(ids: list[str], phones_by_id: dict[str, list[str]], fixed: set[str],
                              validation_size: int, transcripts: dict[str, str] | None = None
                              ) -> dict[str, list[str]]:
    """Keep the validation clips independent without leaving validation-only symbols."""
    groups: dict[str, list[str]] = {}
    for key in ids:
        text_key = (re.sub(r"[^\w]+", " ", normalize_text(transcripts[key]).casefold()).strip()
                    if transcripts is not None else key)
        groups.setdefault(text_key, []).append(key)
    fixed = {key for group in groups.values() if fixed.intersection(group) for key in group}
    remaining = [key for key in ids if key not in fixed]
    symbols = {key: set(phones_by_id[key]) for key in ids}
    train_support = Counter(phone for key in remaining for phone in symbols[key])
    unsupported = sorted({phone for key in fixed for phone in symbols[key] if not train_support[phone]})
    if unsupported:
        raise ValueError(f"Fixed validation phones are missing from the training pool: {unsupported}")
    validation = sorted(fixed)
    held_out = set(fixed)
    for group in groups.values():
        if len(validation) >= validation_size:
            break
        if group[0] in fixed:
            continue
        requirements = Counter(phone for key in group for phone in symbols[key])
        if all(train_support[phone] > count for phone, count in requirements.items()):
            train_support.subtract(requirements)
            validation.extend(group)
            held_out.update(group)
    if not validation:
        raise ValueError("No validation clips can be held out without losing training phone coverage")
    return {"train": [key for key in ids if key not in held_out], "validation": validation}


def build_cache(root: Path, alignment_root: Path, output: Path, config: Config,
                phonemize: EnglishPhonemizer, metadata: Path | None = None,
                validation_ids: set[str] | None = None, reuse_features: Path | None = None) -> None:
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
        reused = 0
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
                feature_path = cache / "features" / f"{utterance}.npz"
                previous = reuse_features / feature_path.name if reuse_features else None
                reuse = False
                if previous and previous.is_file():
                    try:
                        with np.load(previous, allow_pickle=False) as saved:
                            reuse = (np.array_equal(saved["durations"], durations)
                                     and saved["mel"].shape == (frames, config.audio.n_mels)
                                     and all(saved[key].shape == (frames,) for key in ("pitch", "energy", "voiced"))
                                     and saved["voiced"].dtype == np.bool_
                                     and all(saved[key].dtype == np.float32 and np.isfinite(saved[key]).all()
                                             for key in ("mel", "pitch", "energy")))
                    except (OSError, ValueError, KeyError, BadZipFile):
                        LOGGER.warning("Recomputing incomplete features for %s", utterance)
                if reuse:
                    shutil.copyfile(previous, feature_path)
                    reused += 1
                else:
                    features = extractor(wave)
                    if any(len(value) != frames or not np.isfinite(value).all() for value in features.values()):
                        raise ValueError("Non-finite features or feature frame mismatch")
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
        fixed = validation_ids or set()
        if fixed - phones_by_id.keys() or len(fixed) >= len(ids):
            raise ValueError(f"Invalid fixed validation IDs: {sorted(fixed - phones_by_id.keys())}")
        random.Random(config.training.seed).shuffle(ids)
        n_validation = max(1, min(len(ids) - 1, round(len(ids) * config.data.validation_fraction)))
        splits = split_with_phone_coverage(ids, phones_by_id, fixed, n_validation, dict(records))
        if len(splits["validation"]) < n_validation:
            LOGGER.warning("Held out %d instead of %d clips to preserve training phone coverage",
                           len(splits["validation"]), n_validation)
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
    if reuse_features:
        LOGGER.info("Reused %d validated feature archives", reused)
