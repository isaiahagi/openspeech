"""Measure reference-conditioned and free-running synthesis on a fixed clip list."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import librosa
import numpy as np
import psutil
import torch
from PIL import Image

from openspeech.audio.quality import conditioning_grid, warp_frames
from openspeech.audio.wav import write_wav
from openspeech.config import Config, AudioConfig, DataConfig, ModelConfig, TrainingConfig
from openspeech.data.ctc import CTCAligner, SAMPLE_RATE, phone_error_rate
from openspeech.data.dataset import CachedSpeech, load_manifest
from openspeech.data.preprocessing import read_metadata
from openspeech.models import OpenSpeech
from openspeech.tokenizer import SILENCE
from openspeech.training.checkpoint import load_checkpoint
from openspeech.vocoder.hifigan import HiFiGAN

MODES = ["reference", "predicted_timing", "predicted_prosody", "free", "text"]


def distribution(mel: torch.Tensor) -> list[float]:
    return mel.flatten().quantile(torch.tensor([0.05, 0.5, 0.95])).tolist()


def plot_mels(mels: list[torch.Tensor], path: Path) -> None:
    """Stack panels top to bottom, with identical log-mel color limits."""
    rows = []
    width = max(len(mel) for mel in mels)
    for mel in mels:
        panel = ((mel.T.flip(0).numpy() + 11.5) / 13).clip(0, 1)
        rows.append(np.pad((panel * 255).astype(np.uint8), ((0, 3), (0, width - len(mel)))))
    Image.fromarray(np.concatenate(rows)).save(path)


@torch.inference_mode()
def evaluate(args: argparse.Namespace) -> None:
    state = load_checkpoint(args.checkpoint)
    raw = state["config"]
    config = Config(AudioConfig(**raw["audio"]), ModelConfig(**raw["model"]),
                    DataConfig(**raw["data"]), TrainingConfig(**raw["training"]))
    manifest, fingerprint = load_manifest(args.cache, config)
    expected = state.get("cache_manifest_sha256")
    if state.get("inference_only") and fingerprint != expected:
        raise ValueError("Cross-cache evaluation needs the original training checkpoint and training IDs")
    if expected and fingerprint != expected and not args.cross_cache:
        raise ValueError("Evaluation cache does not match checkpoint provenance (see --cross-cache)")
    if state["vocabulary"] != manifest["vocabulary"]:
        raise ValueError("Checkpoint/cache vocabulary mismatch")
    model = OpenSpeech(config.model, len(state["vocabulary"]), config.audio.n_mels)
    model.load_state_dict(state["model"])
    model.eval()
    train_ids = set(state.get("training_ids", manifest["splits"]["train"]))
    clips = json.loads(args.fixed.read_text(encoding="utf-8"))
    if clips.keys() != {"seen", "held_out"} or not any(clips.values()):
        raise ValueError("Evaluation list must include seen and held_out groups and at least one clip")
    for group, split in (("seen", "train"), ("held_out", "validation")):
        for key in clips[group]:
            if key not in manifest["splits"][split] or (key in train_ids) != (group == "seen"):
                raise ValueError(f"{key} violates {group} split")
    vocoder = HiFiGAN(args.vocoder, args.vocoder_config, config.audio)
    # Create the folder only once the inputs load, so a failed start can be rerun as is.
    args.output.mkdir(parents=True, exist_ok=False)
    process = psutil.Process()
    rows = []
    pending = []
    for split, group in (("train", "seen"), ("validation", "held_out")):
        dataset = CachedSpeech(args.cache, manifest, split, config)
        for key in clips[group]:
            example = dataset[dataset.ids.index(key)]
            outputs, timings = conditioning_grid(model, example, args.modes)
            aligned = outputs["reference"]
            voiced = example["voiced"]
            dur = example["durations"]
            predicted_dur = outputs["free"]["durations"][0]
            row = {
                "id": key, "group": group, "reference_frames": len(example["mel"]),
                "predicted_frames": int(predicted_dur.sum()),
                "duration_mae_frames": (predicted_dur - dur).abs().float().mean().item(),
                "log_f0_mae": (aligned["log_pitch"][0][voiced] - example["pitch"][voiced]).abs().mean().item()
                if voiced.any() else None,
                "log_energy_mae": (aligned["log_energy"][0] - example["energy"]).abs().mean().item(),
                "voicing_accuracy": ((aligned["voiced_logit"][0] >= 0) == voiced).float().mean().item(),
                "target_voicing_rate": voiced.float().mean().item(),
                "predicted_voicing_rate": (aligned["voiced_logit"][0] >= 0).float().mean().item(),
                "reference_quantiles": distribution(example["mel"]), "modes": {},
            }
            panels = [example["mel"]]
            native_phones = [state["vocabulary"][i] for i in example["phones"].tolist()]
            if "text" in args.modes:
                # Remove oracle pauses; match the boundary-only phone sequence used by inference.py.
                silence_id = state["vocabulary"].index(SILENCE)
                text_phones = torch.cat((torch.tensor([silence_id]),
                                         example["phones"][example["phones"] != silence_id],
                                         torch.tensor([silence_id])))
                start = perf_counter()
                outputs["text"] = model(text_phones[None], torch.tensor([len(text_phones)]))
                timings["text"] = perf_counter() - start
            for mode in args.modes:
                if mode not in outputs:
                    row["modes"][mode] = {"skipped": "Reference prosody has a zero-frame phone"}
                    panels.append(example["mel"].new_full(example["mel"].shape, -11.5))
                    continue
                output = outputs[mode]
                mel = output["mel"][0]
                panels.append(mel)
                compared = None if mode == "text" else warp_frames(mel, output["durations"][0], dur)
                start = perf_counter()
                signal = vocoder.synthesize(mel)
                elapsed = perf_counter() - start
                metrics = {
                    "mel_mae": (compared - example["mel"]).abs().mean().item() if compared is not None else None,
                    "mel_quantiles": distribution(mel), "audio_peak": signal.abs().max().item(),
                    "audio_rms": signal.square().mean().sqrt().item(),
                    "rtf": (elapsed + timings.get(mode, 0)) / (signal.numel() / config.audio.sample_rate),
                }
                write_wav(args.output / f"{key}_{mode}.wav", signal, config.audio.sample_rate)
                pending.append((key, metrics, signal.numpy(), [p for p in native_phones if p != SILENCE]))
                row["modes"][mode] = metrics
            plot_mels(panels, args.output / f"{key}_mels.png")
            rows.append(row)
            print(f"Rendered {group} {key}", flush=True)
    del vocoder, model
    recognizer = CTCAligner(args.model_cache)
    for _, metrics, wave, phones in pending:
        waveform = librosa.resample(wave, orig_sr=config.audio.sample_rate, target_sr=SAMPLE_RATE)
        expected_phones = [recognizer.vocabulary[phone] for phone in phones]
        observed = recognizer.greedy_phones(recognizer.emissions(waveform))
        metrics["phone_error"] = phone_error_rate(expected_phones, observed)
        metrics["phone_count"] = len(expected_phones)
    del recognizer
    if args.word_dataset:
        from openspeech.audio.word_recognition import WordRecognizer

        texts = dict(read_metadata(args.word_dataset))
        recognizer = WordRecognizer(args.word_model_cache)
        for key, metrics, wave, _ in pending:
            waveform = librosa.resample(wave, orig_sr=config.audio.sample_rate, target_sr=SAMPLE_RATE)
            decoded, rate, words = recognizer.score(waveform, texts[key])
            metrics.update(word_hypothesis=decoded, word_error=rate, word_count=words)
    memory = process.memory_info()
    summary = {}
    for group in clips:
        summary[group] = {}
        for mode in args.modes:
            results = [row["modes"][mode] for row in rows
                       if row["group"] == group and "phone_error" in row["modes"][mode]]
            if not results:
                continue
            mel_errors = [r["mel_mae"] for r in results if r["mel_mae"] is not None]
            summary[group][mode] = {
                "phone_error": sum(r["phone_error"] * r["phone_count"] for r in results)
                / sum(r["phone_count"] for r in results),
                "mean_mel_mae": float(np.mean(mel_errors)) if mel_errors else None,
                "mean_rtf": float(np.mean([r["rtf"] for r in results])),
            }
            if "word_error" in results[0]:
                summary[group][mode]["word_error"] = sum(r["word_error"] * r["word_count"] for r in results) / sum(
                    r["word_count"] for r in results)
    report = {"checkpoint": str(args.checkpoint), "updates": state.get("updates"),
              "peak_working_set_mib": getattr(memory, "peak_wset", memory.rss) / 1024**2,
              "plot_order": ["source", *args.modes], "summary": summary, "clips": rows}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixed", type=Path, default=Path("configs/quality_eval.json"))
    parser.add_argument("--vocoder", type=Path, default=Path("checkpoints/hifigan/generator_v1"))
    parser.add_argument("--vocoder-config", type=Path, default=Path("checkpoints/hifigan/config_v1.json"))
    parser.add_argument("--model-cache", type=Path, default=Path("cache/ctc"))
    parser.add_argument("--word-dataset", type=Path, help="LJSpeech transcripts for optional Whisper WER")
    parser.add_argument("--word-model-cache", type=Path, default=Path("cache/whisper"))
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES[:4])
    parser.add_argument("--threads", type=int, default=4, choices=range(1, 9))
    parser.add_argument("--cross-cache", action="store_true",
                        help="Evaluate on a different cache (same vocabulary required); held-out clips are "
                             "still checked against the checkpoint's own training IDs")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    evaluate(args)


if __name__ == "__main__":
    main()
