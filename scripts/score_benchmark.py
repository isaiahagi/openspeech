"""Score every system in a benchmark directory with the same recognizers.

Recognizers load one at a time and are released before the next (peak RAM ~1.5 GiB).
All outputs are resampled to 16 kHz for recognition only.

  WER / CER  Whisper base.en (pinned), Whisper English normalizer on both sides
  PER        wav2vec2 eSpeak phone recognizer (pinned) vs eSpeak phones of the prompt

These are automated intelligibility proxies, not naturalness measurements. PER is
measured against eSpeak's pronunciation, which favors systems sharing that frontend.
"""

import argparse
import csv
import gc
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from benchmarks.common import validate_prompt_ids
from benchmarks.score_cache import SCORE_KEYS, WORD_KEYS, cached_score, load_scores, score_input, write_scores
from openspeech.audio.word_recognition import BENCHMARK_MODEL, BENCHMARK_REVISION, WordRecognizer
from openspeech.data.ctc import MODEL_ID, MODEL_REVISION, SAMPLE_RATE, CTCAligner, phone_error_rate
from openspeech.tokenizer import EnglishPhonemizer
from openspeech.tokenizer.normalize import TEXT_NORMALIZER

PROTOCOL = {
    "version": 1,
    "words": f"{BENCHMARK_MODEL}@{BENCHMARK_REVISION}",
    "phones": f"{MODEL_ID}@{MODEL_REVISION}",
    "phone_reference_normalizer": TEXT_NORMALIZER,
}
WORD_PROTOCOL = PROTOCOL | {"phones": None, "phone_reference_normalizer": None}


def edits(reference: list, hypothesis: list) -> int:
    return round(phone_error_rate(reference, hypothesis) * len(reference)) if reference else len(hypothesis)


def load_16k(path: Path) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float32")
    if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all() or rate <= 0:
        raise ValueError(f"Expected nonempty, finite mono audio: {path}")
    return librosa.resample(wave, orig_sr=rate, target_sr=SAMPLE_RATE) if rate != SAMPLE_RATE else wave


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="Directory holding <system>/synthesis.json folders")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--word-model-cache", type=Path, default=Path("cache/whisper"))
    parser.add_argument("--phone-model-cache", type=Path, default=Path("cache/ctc"))
    parser.add_argument("--words-only", action="store_true", help="Skip the phone recognizer and omit PER")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    systems = {path.parent.name: json.loads(path.read_text(encoding="utf-8"))
               for path in sorted(args.benchmark.glob("*/synthesis.json"))}
    if not systems:
        raise SystemExit("No synthesis.json files found")

    protocol = WORD_PROTOCOL if args.words_only else PROTOCOL
    score_keys = WORD_KEYS if args.words_only else SCORE_KEYS
    cache_name = "word-scores.json" if args.words_only else "scores.json"
    report_prefix = "word-" if args.words_only else ""
    pending, word_pending, fingerprints = {}, {}, {}
    for name, summary in systems.items():
        if not summary["items"]:
            parser.error(f"{name} has no synthesized prompts")
        validate_prompt_ids(summary["items"])
        full_cache = load_scores(args.benchmark / name / "scores.json", PROTOCOL)
        words_cache = load_scores(args.benchmark / name / "word-scores.json", WORD_PROTOCOL)
        fingerprints[name] = {}
        for item in summary["items"]:
            key = item["id"]
            inputs = score_input(item, args.benchmark / name / "raw" / f"{key}.wav")
            fingerprints[name][key] = inputs
            full = cached_score(full_cache.get(key), inputs)
            if full is not None:
                item.update({field: full[field] for field in score_keys})
                continue
            words = cached_score(words_cache.get(key), inputs, WORD_KEYS)
            if words is not None:
                item.update(words)
            else:
                word_pending.setdefault(name, []).append(item)
            if not args.words_only:
                pending.setdefault(name, []).append(item)
    recognizer = WordRecognizer(args.word_model_cache, BENCHMARK_MODEL, BENCHMARK_REVISION) if word_pending else None
    for name, items in word_pending.items():
        for item in items:
            wave = load_16k(args.benchmark / name / "raw" / f"{item['id']}.wav")
            hypothesis, _, _ = recognizer.score(wave, item["text"])
            ref_words = recognizer.normalize(item["text"]).split()
            hyp_words = recognizer.normalize(hypothesis).split()
            vocab = {w: i for i, w in enumerate(dict.fromkeys(ref_words + hyp_words))}
            ref_chars, hyp_chars = list(" ".join(ref_words)), list(" ".join(hyp_words))
            item.update(asr_hypothesis=hypothesis, word_count=len(ref_words), char_count=len(ref_chars),
                        word_edits=edits([vocab[w] for w in ref_words], [vocab[w] for w in hyp_words]),
                        char_edits=edits(ref_chars, hyp_chars))
        print(f"WER pass: {name}", flush=True)
        write_scores(args.benchmark / name / "word-scores.json", WORD_PROTOCOL, {
            item["id"]: {"inputs": fingerprints[name][item["id"]], "scores": {k: item[k] for k in WORD_KEYS}}
            for item in systems[name]["items"]
        })
    del recognizer
    gc.collect()

    if pending and not args.words_only:
        phonemize = EnglishPhonemizer(expand=True)
        aligner = CTCAligner(args.phone_model_cache)
        for name, items in pending.items():
            for item in items:
                expected = [aligner.vocabulary[p] for p in phonemize(item["text"]) if p in aligner.vocabulary]
                observed = aligner.greedy_phones(aligner.emissions(load_16k(args.benchmark / name / "raw" / f"{item['id']}.wav")))
                item.update(phone_count=len(expected), phone_edits=edits(expected, observed))
            print(f"PER pass: {name}", flush=True)
        del aligner
        gc.collect()
    for name in pending:
        write_scores(args.benchmark / name / cache_name, protocol, {
            item["id"]: {"inputs": fingerprints[name][item["id"]], "scores": {k: item[k] for k in score_keys}}
            for item in systems[name]["items"]
        })

    rows, table = [], []
    for name, summary in systems.items():
        groups = {"all": summary["items"]}
        for item in summary["items"]:
            groups.setdefault(item["set"], []).append(item)
        result = {"system": name}
        for group, items in groups.items():
            total = lambda key: sum(i[key] for i in items)
            result[group] = {
                "prompts": len(items),
                "wer": total("word_edits") / total("word_count"),
                "cer": total("char_edits") / total("char_count"),
                "per": total("phone_edits") / total("phone_count") if not args.words_only and total("phone_count") else None,
                "aggregate_rtf": total("synthesis_seconds") / total("seconds"),
                "p95_rtf": float(np.percentile([i["rtf"] for i in items], 95)),
                "p95_synthesis_seconds": float(np.percentile([i["synthesis_seconds"] for i in items], 95)),
                "mean_peak": float(np.mean([i["peak"] for i in items])),
                "mean_rms": float(np.mean([i["rms"] for i in items])),
                "clipped_prompts": sum(i["clipped_fraction"] > 0 for i in items),
                "mean_leading_silence_s": float(np.mean([i["leading_silence_s"] for i in items])),
                "mean_trailing_silence_s": float(np.mean([i["trailing_silence_s"] for i in items])),
                "mean_longest_pause_s": float(np.mean([i["longest_pause_s"] for i in items])),
                "seconds_per_word": total("seconds") / total("word_count"),
            }
        for key in ("family", "total_parameters", "acoustic_parameters", "deployable_fp32_weights_mib",
                    "peak_process_ram_mib", "process_ram_metric", "native_sample_rate", "threads", "load_seconds"):
            result[key] = summary.get(key)
        table.append(result)
        for item in summary["items"]:
            rows.append({"system": name, **{k: item.get(k) for k in (
                "id", "set", "category", "text", "asr_hypothesis", "word_count", "word_edits", "char_count",
                "char_edits", "phone_count", "phone_edits", "seconds", "synthesis_seconds", "rtf", "peak",
                "rms", "clipped_fraction", "leading_silence_s", "trailing_silence_s", "longest_pause_s")}})
    (args.benchmark / f"{report_prefix}results.json").write_text(json.dumps(
         {"recognizers": {"words": protocol["words"], "phones": protocol["phones"]},
          "scoring_protocol": protocol,
         "systems": table}, indent=2) + "\n", encoding="utf-8")
    with (args.benchmark / f"{report_prefix}results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (args.benchmark / f"{report_prefix}summary.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["system", "set", "prompts", "wer", "cer", "per", "aggregate_rtf", "peak_process_ram_mib",
                  "total_parameters", "acoustic_parameters", "deployable_fp32_weights_mib", "native_sample_rate"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in table:
            for group in [g for g in ("all", "showcase", "dev", "final") if g in result]:
                writer.writerow({"system": result["system"], "set": group, **{k: result[group][k] for k in (
                    "prompts", "wer", "cer", "per", "aggregate_rtf")}, **{k: result[k] for k in fields[7:]}})
    for result in table:
        a = result["all"]
        per = f"{a['per']:.1%}" if a["per"] is not None else "n/a"
        peak = result["peak_process_ram_mib"]
        ram = f"{peak:.0f} MiB" if peak is not None else "n/a"
        print(f"{result['system']:28s} WER {a['wer']:.1%}  CER {a['cer']:.1%}  PER {per}  "
              f"RTF {a['aggregate_rtf']:.3f}  RAM {ram}")


if __name__ == "__main__":
    main()
