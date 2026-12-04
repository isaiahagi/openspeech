import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmarks.common import SynthesisRecorder, load_prompts, sha256_file
from openspeech.config import AudioConfig, ModelConfig
from openspeech.models import OpenSpeech
from openspeech.tokenizer import EnglishPhonemizer, SILENCE, Vocabulary
from openspeech.tokenizer.boundary_trace import locate_boundary
from openspeech.tokenizer.fallback import supported_phones
from openspeech.training.checkpoint import load_checkpoint
from openspeech.vocoder.hifigan import HiFiGAN
from scripts.inference import prepare_input


def boundary_frames(phones: list[str], durations: list[int], spoken_cut: int) -> dict:
    if len(phones) != len(durations) or min(durations, default=-1) < 0 or spoken_cut < 1:
        raise ValueError("Invalid phone timing grid")
    spoken = [index for index, phone in enumerate(phones) if phone != SILENCE]
    if spoken_cut >= len(spoken):
        raise ValueError("Expected an internal spoken boundary")
    left, right = spoken[spoken_cut - 1:spoken_cut + 1]
    start = sum(durations[:left + 1])
    end = sum(durations[:right])
    return {"left_phone": phones[left], "right_phone": phones[right], "left_frames": durations[left],
            "right_frames": durations[right], "boundary_start_frame": start, "boundary_end_frame": end,
            "silence_token_frames": end - start}


def local_quiet(wave: np.ndarray, center: int, rate: int, radius_ms: int) -> dict:
    radius, hop = round(rate * radius_ms / 1000), max(1, round(rate * 0.005))
    window = wave[max(0, center - radius):min(len(wave), center + radius)]
    count = len(window) // hop
    rms = np.sqrt(np.square(window[:count * hop].reshape(count, hop), dtype=np.float64).mean(axis=1))
    quiet = rms < 0.01
    changes = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    longest = max(changes[1::2] - changes[::2], default=0)
    return {"local_quiet_ms": float(1000 * longest * hop / rate),
            "quiet_touches_window_edge": bool(len(quiet) and (quiet[0] or quiet[-1]))}


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Trace and isolate a phrase boundary using identical spoken phones.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, default=Path("configs/kokoro_challenge.json"))
    parser.add_argument("--prompt", default="ab-11")
    parser.add_argument("--after", default="air,", help="Unique text ending immediately at the boundary")
    parser.add_argument("--vocoder", type=Path, default=Path("checkpoints/hifigan/generator_v1"))
    parser.add_argument("--vocoder-config", type=Path, default=Path("checkpoints/hifigan/config_v1.json"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--radius-ms", type=int, default=300, help="Half-width of the local WAV measurement window")
    args = parser.parse_args()
    if args.threads < 1 or not 25 <= args.radius_ms <= 2000 or args.output.exists():
        parser.error("Use positive threads, a 25–2,000 ms radius, and a new output directory")
    prompt = next((p for p in load_prompts(args.prompts, ["dev"]) if p["id"] == args.prompt), None)
    if prompt is None or not args.after or prompt["text"].count(args.after) != 1:
        parser.error("Select a dev prompt containing the boundary marker exactly once")
    text = prompt["text"]
    torch.set_num_threads(args.threads)
    started = perf_counter()
    state = load_checkpoint(args.checkpoint)
    audio = AudioConfig(**state["config"]["audio"])
    config = ModelConfig(**state["config"]["model"])
    vocabulary = Vocabulary(state["vocabulary"])
    model = OpenSpeech(config, len(vocabulary.symbols), audio.n_mels).eval()
    model.load_state_dict(state["model"])
    updates = state.get("updates")
    del state
    phonemize = EnglishPhonemizer(expand=True)
    full = phonemize(text)
    offset = text.index(args.after) + len(args.after)
    cut, method = locate_boundary(text, offset, phonemize, full)
    left = supported_phones(full[:cut], vocabulary)
    right = supported_phones(full[cut:], vocabulary)
    if left + right != supported_phones(full, vocabulary):
        raise ValueError("Phone aliases cross the selected boundary")
    if len(left) + len(right) + 3 > config.max_phonemes:
        raise ValueError("Isolated silence would exceed the model input limit")
    variants = {
        "default": prepare_input(text, phonemize, vocabulary, config.max_phonemes),
        "punctuation-pauses": prepare_input(text, phonemize, vocabulary, config.max_phonemes, punctuation_pauses=True),
        "one-silence-token": vocabulary.encode([SILENCE, *left, SILENCE, *right, SILENCE]),
    }
    vocoder = HiFiGAN(args.vocoder, args.vocoder_config, audio)
    load_seconds = perf_counter() - started
    vocoder.synthesize(model(torch.tensor([variants["default"]]), torch.tensor([len(variants["default"])]))["mel"][0])
    provenance = {"checkpoint_sha256": sha256_file(args.checkpoint), "updates": updates, "threads": args.threads,
                  "vocoder_sha256": sha256_file(args.vocoder), "vocoder_config_sha256": sha256_file(args.vocoder_config)}
    report = {"prompt": args.prompt, "after": args.after, "text": text, "mapping": method, "raw_phone_cut": cut,
              "model_spoken_phone_cut": len(left), "quiet_threshold_dbfs": -40,
              "quiet_window_radius_ms": args.radius_ms, **provenance, "variants": {}}
    for label, ids in variants.items():
        phones = [vocabulary.symbols[index] for index in ids]
        if [phone for phone in phones if phone != SILENCE] != left + right:
            raise ValueError(f"{label} changed the spoken phone sequence")
        recorder = SynthesisRecorder(args.output, label, provenance)
        begin = perf_counter()
        output = model(torch.tensor([ids]), torch.tensor([len(ids)]))
        wave = vocoder.synthesize(output["mel"][0]).numpy()
        elapsed = perf_counter() - begin
        info = boundary_frames(phones, output["durations"][0].tolist(), len(left))
        center = (info["boundary_start_frame"] + info["boundary_end_frame"]) * audio.hop_length // 2
        info["silence_token_ms"] = 1000 * info["silence_token_frames"] * audio.hop_length / audio.sample_rate
        info.update(local_quiet(wave, center, audio.sample_rate, args.radius_ms))
        recorder.add(prompt, wave, audio.sample_rate, elapsed)
        recorder.finish(load_seconds)
        report["variants"][label] = info | {"same_input_as_default": ids == variants["default"]}
    (args.output / "boundary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
