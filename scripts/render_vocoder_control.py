import argparse
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

from benchmarks.common import SynthesisRecorder, safe_label, sha256_file
from openspeech.config import load_config
from openspeech.data.dataset import load_manifest
from openspeech.data.preprocessing import read_metadata
from openspeech.vocoder.hifigan import HiFiGAN


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Render matched dev recordings and vocoder copies from reference mels.")
    parser.add_argument("--cache", type=Path, default=Path("cache/ljspeech-full"))
    parser.add_argument("--dataset", type=Path, default=Path("datasets/ljspeech-full/LJSpeech-1.1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocoder", nargs=3, action="append", required=True, metavar=("LABEL", "WEIGHTS", "CONFIG"))
    parser.add_argument("--clips", type=int, default=32)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()
    if args.clips < 1 or args.threads < 1:
        parser.error("Clip and thread counts must be positive")
    labels = [safe_label(entry[0]).casefold() for entry in args.vocoder] + ["recorded-reference"]
    if len(labels) != len(set(labels)):
        parser.error("Vocoder labels must be unique")
    for _, weights, configuration in args.vocoder:
        for file in (weights, configuration):
            if not Path(file).is_file():
                parser.error(f"Missing vocoder artifact: {file}")
    torch.set_num_threads(args.threads)
    config = load_config(Path("configs/openspeech_0.2.0_full.yaml"))
    manifest, digest = load_manifest(args.cache, config)
    ids = manifest["splits"]["validation"]
    if args.clips > len(ids):
        parser.error("Requested more clips than available in validation")
    chosen = sorted(random.Random(args.seed).sample(sorted(ids), args.clips))
    texts = dict(read_metadata(args.dataset))
    prompts = [{"id": key, "text": texts[key], "set": "dev", "category": "reference-control"} for key in chosen]
    provenance = {"cache_manifest_sha256": digest, "seed": args.seed, "threads": args.threads,
                  "native_sample_rate": config.audio.sample_rate}
    args.output.mkdir(parents=True, exist_ok=False)
    reference = SynthesisRecorder(args.output, "recorded-reference", {
        **provenance, "conditioning": "original waveform, no synthesis",
    })
    for prompt in prompts:
        wave, rate = sf.read(args.dataset / "wavs" / f"{prompt['id']}.wav", dtype="float32")
        reference.add(prompt, wave, rate, 0.0)
    reference.finish(0.0)
    for name, weights, settings in args.vocoder:
        weights, settings = Path(weights), Path(settings)
        started = perf_counter()
        vocoder = HiFiGAN(weights, settings, config.audio)
        load_seconds = perf_counter() - started
        vocoder.synthesize(torch.zeros(25, config.audio.n_mels))
        recorder = SynthesisRecorder(args.output, name, {
            **provenance, "family": f"HiFi-GAN {vocoder.variant}", "conditioning": "recorded reference mels",
            "vocoder_sha256": sha256_file(weights), "vocoder_config_sha256": sha256_file(settings),
        })
        for prompt in prompts:
            with np.load(args.cache / "features" / f"{prompt['id']}.npz", allow_pickle=False) as features:
                mel = torch.from_numpy(features["mel"])
            started = perf_counter()
            wave = vocoder.synthesize(mel).numpy()
            recorder.add(prompt, wave, config.audio.sample_rate, perf_counter() - started)
        recorder.finish(load_seconds)
        print(f"{name}: {len(prompts)} dev copies", flush=True)
        del vocoder


if __name__ == "__main__":
    main()
