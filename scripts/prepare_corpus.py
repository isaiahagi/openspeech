"""Resumable full-LJSpeech preparation: verify -> split -> align -> features -> manifest.

Every stage records per-utterance decisions as it goes, so an interruption
costs at most the clip in flight. Rerunning a stage skips finished work.

  python -m scripts.prepare_corpus verify   --dataset datasets/ljspeech-full/LJSpeech-1.1
  python -m scripts.prepare_corpus split    --dataset ... --splits configs/splits
  python -m scripts.prepare_corpus align    --dataset ... --work alignments/ljspeech-full
  python -m scripts.prepare_corpus features --dataset ... --work ... --cache cache/ljspeech-full
  python -m scripts.prepare_corpus manifest --dataset ... --work ... --cache ... --splits configs/splits
"""

import argparse
import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ARCHIVE_SHA256 = "be1a30453f28eb8dd26af4101ae40cbf2c50413b1bb21936cbcdc6fae3de8aa5"
EXPECTED_CLIPS = 13100
PRIOR_ALIGNMENTS = Path("alignments/ljspeech-950-screened")
PRIOR_CACHE = Path("cache/ljspeech-950-screened")
FIXED_EVAL = Path("configs/quality_eval.json")
EXTRA_HELD_OUT = ["LJ021-0176", "LJ009-0020", "LJ005-0028", "LJ024-0049", "LJ015-0028", "LJ014-0309"]


def read_decisions(path: Path) -> dict[str, dict]:
    decisions = {}
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        # A last line without a newline was cut off mid-write; that clip is simply redone.
        for line in text[:text.rfind("\n") + 1].splitlines():
            if line.strip():
                record = json.loads(line)
                decisions[record["id"]] = record
    return decisions


def discard_partial_line(path: Path) -> None:
    """Remove a half-written final record so the next one starts on its own line."""
    if not path.is_file() or not path.stat().st_size:
        return
    with path.open("rb+") as stream:
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) != b"\n":
            stream.seek(0)
            stream.truncate(stream.read().rfind(b"\n") + 1)


def append(path: Path, record: dict) -> None:
    discard_partial_line(path)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def text_key(text: str) -> str:
    from openspeech.tokenizer import normalize_text
    return re.sub(r"[^\w]+", " ", normalize_text(text).casefold()).strip()


# --------------------------------------------------------------------------- verify
def verify(args) -> None:
    import soundfile as sf

    root = args.dataset
    report_path = root.parent / "integrity.json"
    archive = args.archive
    digest = None
    if archive and archive.is_file():
        sha = hashlib.sha256()
        with archive.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 22), b""):
                sha.update(block)
        digest = sha.hexdigest()
        if digest != ARCHIVE_SHA256:
            raise SystemExit(f"Archive SHA-256 mismatch: {digest}")
    rows = [line for line in (root / "metadata.csv").read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    rejected, durations, clipped = {}, {}, {}
    seen = set()
    for row in rows:
        parts = row.split("|")
        key = parts[0]
        if len(parts) != 3 or not re.fullmatch(r"LJ\d{3}-\d{4}", key) or key in seen:
            rejected[key] = "malformed or duplicate metadata row"
            continue
        seen.add(key)
        if not parts[1].strip() or not parts[2].strip():
            rejected[key] = "empty transcript"
            continue
        path = root / "wavs" / f"{key}.wav"
        try:
            info = sf.info(path)
            if (info.samplerate, info.channels, info.subtype) != (22050, 1, "PCM_16"):
                raise ValueError(f"unexpected format {info.samplerate} Hz/{info.channels} ch/{info.subtype}")
            audio, _ = sf.read(path, dtype="int16")
        except (OSError, RuntimeError, ValueError) as error:
            rejected[key] = f"unreadable audio: {error}"
            continue
        seconds = len(audio) / 22050
        peak = int(np.abs(audio.astype(np.int32)).max()) if len(audio) else 0
        if not 0.5 <= seconds <= 15 or peak == 0:
            rejected[key] = f"implausible duration {seconds:.2f} s or silent"
            continue
        full_scale = int((np.abs(audio.astype(np.int32)) >= 32766).sum())
        if full_scale:
            clipped[key] = full_scale
        if full_scale > 0.001 * len(audio):
            rejected[key] = f"clipping: {full_scale} full-scale samples"
            continue
        durations[key] = seconds
    wavs = {p.stem for p in (root / "wavs").glob("*.wav")}
    report = {
        "archive_sha256": digest, "archive_sha256_expected": ARCHIVE_SHA256,
        "metadata_rows": len(rows), "wav_files": len(wavs), "orphan_wavs": sorted(wavs - seen),
        "missing_wavs": sorted(seen - wavs), "valid_clips": len(durations),
        "valid_seconds": sum(durations.values()), "rejected": rejected,
        "clips_with_full_scale_samples": clipped,
        "duration_range_seconds": [min(durations.values()), max(durations.values())] if durations else None,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(rows)} rows, {len(wavs)} WAVs, {len(durations)} valid "
          f"({report['valid_seconds'] / 3600:.3f} h), {len(rejected)} rejected -> {report_path}")
    if len(rows) != EXPECTED_CLIPS or len(wavs) != EXPECTED_CLIPS:
        raise SystemExit("Clip count differs from the official 13,100")


# --------------------------------------------------------------------------- split
def split(args) -> None:
    """Fix the final test and development lists before alignment, from metadata alone."""
    from openspeech.data.preprocessing import read_metadata

    records = dict(read_metadata(args.dataset))
    prior = json.loads((PRIOR_CACHE / "manifest.json").read_text(encoding="utf-8"))
    prior_report = json.loads((PRIOR_ALIGNMENTS / "report.json").read_text(encoding="utf-8"))
    previous_subset = (set(prior["splits"]["train"]) | set(prior["splits"]["validation"])
                       | prior_report["accepted"].keys() | prior_report["rejected"].keys()
                       | set(prior_report.get("unscreened", [])))
    fixed = json.loads(FIXED_EVAL.read_text(encoding="utf-8"))
    dev_fixed = set(prior["splits"]["validation"]) | set(fixed["held_out"]) | set(EXTRA_HELD_OUT)
    groups: dict[str, list[str]] = {}
    for key in sorted(records):
        groups.setdefault(text_key(records[key]), []).append(key)
    group_of = {key: name for name, members in groups.items() for key in members}
    # A transcript group touching the earlier 950-clip download can never enter the test set.
    blocked = {group_of[key] for key in previous_subset if key in group_of}
    dev_groups = {group_of[key] for key in dev_fixed}
    candidates = sorted(name for name in groups if name not in blocked and name not in dev_groups)
    random.Random(args.seed).shuffle(candidates)
    test, dev_extra = [], []
    for name in candidates:
        if len(test) < args.test_size:
            test.extend(groups[name])
        elif len(dev_extra) < args.dev_size:
            dev_extra.extend(groups[name])
        else:
            break
    dev = sorted({key for name in dev_groups for key in groups[name]} | set(dev_extra))
    test = sorted(test)
    if set(test) & (previous_subset | set(dev)):
        raise AssertionError("Test leakage")
    args.splits.mkdir(parents=True, exist_ok=True)
    for name, ids in (("test", test), ("dev", dev)):
        path = args.splits / f"ljspeech-full-{name}.txt"
        if path.exists() and path.read_text(encoding="utf-8").split() != ids:
            raise SystemExit(f"{path} exists with different contents; splits are frozen once written")
        path.write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(f"Test candidates {len(test)} (none from the earlier 950-clip download), "
          f"dev candidates {len(dev)} ({len(dev_fixed)} fixed). Seed {args.seed}.")


# --------------------------------------------------------------------------- align
def align(args) -> None:
    import torch

    from openspeech.audio.features import load_wave
    from openspeech.config import DEFAULT_CONFIG, load_config
    from openspeech.data.alignment import aligned_durations
    from openspeech.data.ctc import CTCAligner, MODEL_ID, MODEL_REVISION, write_textgrid
    from openspeech.data.preprocessing import read_metadata
    from openspeech.tokenizer import EnglishPhonemizer
    from openspeech.training.monitor import MemoryGuard

    config = load_config(DEFAULT_CONFIG)
    torch.set_num_threads(args.threads)
    work = args.work
    grids = work / "textgrids"
    grids.mkdir(parents=True, exist_ok=True)
    settings = {"model": MODEL_ID, "revision": MODEL_REVISION, "max_phone_error": 0.35,
                "min_mean_peak": 0.25, "min_phone_peak": 0.003}
    settings_path = work / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text(encoding="utf-8")) != settings:
        raise SystemExit("Existing alignment work used different settings")
    settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    log = work / "decisions.jsonl"
    decided = read_decisions(log)
    integrity = json.loads((args.dataset.parent / "integrity.json").read_text(encoding="utf-8"))
    records = [(key, text) for key, text in read_metadata(args.dataset)]
    phonemize = EnglishPhonemizer()

    # Reuse the identical-gate decisions from the 950-clip screening run.
    prior = json.loads((PRIOR_ALIGNMENTS / "report.json").read_text(encoding="utf-8"))
    if all(prior.get(k) == settings[k] for k in ("model", "revision", "max_phone_error")):
        for key, value in prior["rejected"].items():
            if key not in decided:
                append(log, {"id": key, "status": "rejected", "reason": value, "source": "reused-950"})
                decided[key] = {"status": "rejected"}
        for key, value in prior["accepted"].items():
            source = PRIOR_ALIGNMENTS / f"{key}.TextGrid"
            if key not in decided and source.is_file():
                (grids / source.name).write_bytes(source.read_bytes())
                append(log, {"id": key, "status": "accepted", **value, "source": "reused-950"})
                decided[key] = {"status": "accepted"}
    for key, reason in integrity["rejected"].items():
        if key not in decided:
            append(log, {"id": key, "status": "rejected", "reason": f"integrity: {reason}", "source": "verify"})
            decided[key] = {"status": "rejected"}

    pending = [(key, text) for key, text in records if key not in decided]
    print(f"{len(decided)} decided, {len(pending)} pending", flush=True)
    if not pending:
        return
    guard = MemoryGuard(args.min_available_mib, 4000, max_wait_seconds=args.pressure_wait)
    aligner = CTCAligner(Path("cache/ctc"))
    started = time.perf_counter()
    done = 0
    for key, text in pending:
        if time.perf_counter() - started > args.max_seconds:
            print("Stopped: session time limit", flush=True)
            break
        if guard.under_pressure() and guard.wait_for_recovery() is not None:
            print("Stopped: sustained memory pressure", flush=True)
            break
        path = grids / f"{key}.TextGrid"
        try:
            wave = load_wave(args.dataset / "wavs" / f"{key}.wav", config.audio.sample_rate)
            phones = phonemize(text)
            intervals, error, confidence = aligner.align(wave, config.audio.sample_rate, phones, 0.35)
            temporary = path.with_suffix(".tmp")
            write_textgrid(temporary, intervals, len(wave) / config.audio.sample_rate, config.data.phone_tier)
            frames = len(wave) // config.audio.hop_length
            aligned_durations(temporary, config.data.phone_tier, phones, len(wave), frames, config.audio)
            os.replace(temporary, path)
        except (OSError, ValueError) as failure:
            path.with_suffix(".tmp").unlink(missing_ok=True)
            append(log, {"id": key, "status": "rejected", "reason": str(failure), "source": "aligned"})
        else:
            append(log, {"id": key, "status": "accepted", "greedy_phone_error": error,
                         "mean_phone_peak": confidence, "frames": frames, "source": "aligned"})
        done += 1
        if done % 50 == 0:
            rate = (time.perf_counter() - started) / done
            print(f"{done}/{len(pending)} aligned this session, {rate:.2f} s/clip, "
                  f"ETA {(len(pending) - done) * rate / 3600:.2f} h", flush=True)
    print(f"Session aligned {done} clips in {time.perf_counter() - started:.0f} s", flush=True)


# --------------------------------------------------------------------------- features
_WORKER = {}


def _init_worker(dataset: str) -> None:
    import torch
    torch.set_num_threads(1)
    from openspeech.audio.features import FeatureExtractor
    from openspeech.config import DEFAULT_CONFIG, load_config
    from openspeech.tokenizer import EnglishPhonemizer
    config = load_config(DEFAULT_CONFIG)
    _WORKER.update(config=config, extractor=FeatureExtractor(config.audio),
                   phonemize=EnglishPhonemizer(), dataset=Path(dataset))


def _extract(job: tuple[str, str, str, str]) -> dict:
    from openspeech.audio.features import load_wave
    from openspeech.data.alignment import aligned_durations

    key, text, grid, output = job
    config = _WORKER["config"]
    try:
        wave = load_wave(_WORKER["dataset"] / "wavs" / f"{key}.wav", config.audio.sample_rate)
        frames = len(wave) // config.audio.hop_length
        expected = _WORKER["phonemize"](text)
        phones, durations = aligned_durations(Path(grid), config.data.phone_tier, expected, len(wave),
                                              frames, config.audio)
        if (len(phones) > config.model.max_phonemes or frames > config.model.max_frames
                or durations.max() > config.model.max_phone_frames):
            return {"id": key, "status": "rejected", "reason": "exceeds model phone/frame limits"}
        target = Path(output) / f"{key}.npz"
        prior = PRIOR_CACHE / "features" / f"{key}.npz"
        reused = False
        if prior.is_file():
            with np.load(prior, allow_pickle=False) as saved:
                if (np.array_equal(saved["durations"], durations) and saved["mel"].shape == (frames, 80)
                        and all(np.isfinite(saved[k]).all() for k in ("mel", "pitch", "energy"))):
                    features = {k: saved[k] for k in ("mel", "pitch", "energy", "voiced")}
                    reused = True
        if not reused:
            features = _WORKER["extractor"](wave)
        if any(len(v) != frames or not np.isfinite(v).all() for v in features.values()):
            return {"id": key, "status": "rejected", "reason": "non-finite features or frame mismatch"}
        if int(durations.sum()) != frames:
            return {"id": key, "status": "rejected", "reason": "duration conservation failed"}
        temporary = target.with_name(f"{key}.tmp.npz")
        np.savez(temporary, durations=durations, **features)
        os.replace(temporary, target)
        return {"id": key, "status": "ok", "phones": phones, "frames": frames, "reused": reused,
                "seconds": len(wave) / config.audio.sample_rate,
                "sha256": hashlib.sha256(target.read_bytes()).hexdigest()}
    except (OSError, ValueError, KeyError, IndexError) as error:
        return {"id": key, "status": "rejected", "reason": str(error)}


def features(args) -> None:
    from openspeech.data.preprocessing import read_metadata
    from openspeech.training.monitor import MemoryGuard

    texts = dict(read_metadata(args.dataset))
    accepted = [key for key, record in read_decisions(args.work / "decisions.jsonl").items()
                if record["status"] == "accepted"]
    (args.cache / "features").mkdir(parents=True, exist_ok=True)
    index_path = args.cache / "index.jsonl"
    done = read_decisions(index_path)
    jobs = [(key, texts[key], str(args.work / "textgrids" / f"{key}.TextGrid"), str(args.cache / "features"))
            for key in sorted(accepted) if key not in done]
    print(f"{len(done)} finished, {len(jobs)} to extract with {args.workers} workers", flush=True)
    guard = MemoryGuard(args.min_available_mib, 4000, max_wait_seconds=args.pressure_wait)
    started = time.perf_counter()
    with ProcessPoolExecutor(args.workers, initializer=_init_worker, initargs=(str(args.dataset),)) as pool:
        for count, result in enumerate(pool.map(_extract, jobs, chunksize=4), 1):
            append(index_path, result)
            if count % 200 == 0:
                rate = (time.perf_counter() - started) / count
                print(f"{count}/{len(jobs)} features, {rate:.3f} s/clip wall, "
                      f"{guard.snapshot()['system_available_mib']:.0f} MiB available", flush=True)
            if time.perf_counter() - started > args.max_seconds:
                print("Stopped: session time limit (in-flight results are discarded)", flush=True)
                pool.shutdown(cancel_futures=True)
                break


# --------------------------------------------------------------------------- manifest
def manifest(args) -> None:
    from openspeech.audio.features import FEATURE_FRONTEND
    from openspeech.config import DEFAULT_CONFIG, PROJECT_METADATA, load_config
    from openspeech.data.preprocessing import read_metadata
    from openspeech.tokenizer import FRONTEND, PAD, SILENCE, Vocabulary

    config = load_config(DEFAULT_CONFIG)
    texts = dict(read_metadata(args.dataset))
    decisions = read_decisions(args.work / "decisions.jsonl")
    index = read_decisions(args.cache / "index.jsonl")
    ok = {key: record for key, record in index.items() if record["status"] == "ok"
          and (args.cache / "features" / f"{key}.npz").is_file()}
    test_ids = set((args.splits / "ljspeech-full-test.txt").read_text(encoding="utf-8").split())
    dev_ids = set((args.splits / "ljspeech-full-dev.txt").read_text(encoding="utf-8").split())
    train = sorted(key for key in ok if key not in test_ids | dev_ids)
    inventory = {phone for key in train for phone in ok[key]["phones"]}
    excluded = {}
    splits = {"train": train, "validation": [], "test": []}
    for name, ids in (("validation", dev_ids), ("test", test_ids)):
        for key in sorted(ids & ok.keys()):
            missing = set(ok[key]["phones"]) - inventory
            if missing:
                excluded[key] = f"{name} clip uses phones absent from training: {sorted(missing)}"
            else:
                splits[name].append(key)
    vocabulary = Vocabulary([PAD, SILENCE, *sorted(inventory - {SILENCE})])

    def digest_of(keys) -> str:
        digest = hashlib.sha256()
        for key in sorted(keys):
            digest.update(key.encode("ascii"))
            digest.update(bytes.fromhex(ok[key]["sha256"]))
        return digest.hexdigest()

    # The training manifest holds only train and validation, so training and
    # checkpoint selection cannot read the final test split. Test IDs live apart.
    examples = {key: vocabulary.encode(ok[key]["phones"]) for name in ("train", "validation")
                for key in splits[name]}
    payload = {
        **PROJECT_METADATA, "audio": config.to_dict()["audio"], "feature_frontend": FEATURE_FRONTEND,
        "text_frontend": FRONTEND, "vocabulary": list(vocabulary.symbols),
        "splits": {"train": splits["train"], "validation": splits["validation"]},
        "examples": examples, "features_sha256": digest_of(examples), "excluded_length": [],
    }
    (args.cache / "manifest.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8")
    (args.cache / "test-split.json").write_text(json.dumps({
        "purpose": "final test only; never used for training or checkpoint selection",
        "ids": splits["test"], "features_sha256": digest_of(splits["test"]),
        "examples": {key: vocabulary.encode(ok[key]["phones"]) for key in splits["test"]},
    }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    reasons = Counter()
    for record in decisions.values():
        if record["status"] == "rejected":
            reason = record["reason"]
            reasons[("integrity" if reason.startswith("integrity") else
                     "weak forced path" if "Weak forced path" in reason else
                     "greedy phone error" if "Greedy phone error" in reason else
                     "phones outside CTC inventory" if "outside CTC" in reason else "other")] += 1
    feature_rejections = {k: r["reason"] for k, r in index.items() if r["status"] != "ok"}
    stats = {
        "metadata_clips": len(texts), "alignment_decided": len(decisions),
        "alignment_accepted": sum(r["status"] == "accepted" for r in decisions.values()),
        "alignment_rejected": sum(r["status"] == "rejected" for r in decisions.values()),
        "alignment_rejection_reasons": dict(reasons), "feature_rejections": feature_rejections,
        "split_exclusions": excluded, "vocabulary_size": len(vocabulary.symbols),
        "splits": {name: {"clips": len(ids), "seconds": sum(ok[k]["seconds"] for k in ids),
                          "frames": sum(ok[k]["frames"] for k in ids)} for name, ids in splits.items()},
        "accepted_seconds": sum(r["seconds"] for r in ok.values()),
    }
    (args.cache / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in stats.items() if k not in {"feature_rejections", "split_exclusions"}},
                     indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["verify", "split", "align", "features", "manifest"])
    parser.add_argument("--dataset", type=Path, default=Path("datasets/ljspeech-full/LJSpeech-1.1"))
    parser.add_argument("--archive", type=Path, default=Path("datasets/downloads/LJSpeech-1.1.tar.bz2"))
    parser.add_argument("--work", type=Path, default=Path("alignments/ljspeech-full"))
    parser.add_argument("--cache", type=Path, default=Path("cache/ljspeech-full"))
    parser.add_argument("--splits", type=Path, default=Path("configs/splits"))
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--test-size", type=int, default=400)
    parser.add_argument("--dev-size", type=int, default=250)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--max-seconds", type=float, default=float("inf"))
    parser.add_argument("--min-available-mib", type=int, default=640)
    parser.add_argument("--pressure-wait", type=int, default=1800)
    args = parser.parse_args()
    if min(args.threads, args.workers) < 1 or not args.max_seconds > 0:
        parser.error("--threads, --workers and --max-seconds must be positive")
    globals()[args.stage](args)


if __name__ == "__main__":
    main()
