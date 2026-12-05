"""Reconstruct recorded audio from its measured log-mel features using HiFi-GAN."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from openspeech.audio.features import FeatureExtractor, load_wave
from openspeech.audio.wav import write_wav
from openspeech.config import DEFAULT_CONFIG, load_config
from openspeech.vocoder.hifigan import HiFiGAN


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--output", type=Path, default=Path("samples/reference_reconstruction.wav"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--vocoder-checkpoint", type=Path, default=Path("checkpoints/hifigan/generator_v1"))
    parser.add_argument("--vocoder-config", type=Path, default=Path("checkpoints/hifigan/config_v1.json"))
    args = parser.parse_args()
    if args.reference.resolve() == args.output.resolve():
        parser.error("Reference and output must be different files")
    for label, path in (("reference audio", args.reference), ("HiFi-GAN weights", args.vocoder_checkpoint),
                        ("HiFi-GAN config", args.vocoder_config)):
        if not path.is_file():
            parser.error(f"Missing {label}: {path}")
    config = load_config(args.config)
    torch.set_num_threads(config.training.cpu_threads)
    start = perf_counter()
    wave = load_wave(args.reference, config.audio.sample_rate)
    mel = FeatureExtractor(config.audio).mel(wave)
    vocoder = HiFiGAN(args.vocoder_checkpoint, args.vocoder_config, config.audio)
    result = vocoder.synthesize(mel)
    write_wav(args.output, result, config.audio.sample_rate)
    print(f"Reference mel {tuple(mel.shape)}; {result.numel()} samples, peak {result.abs().max():.4f}, "
          f"RMS {result.square().mean().sqrt():.4f}; {perf_counter() - start:.2f}s, {args.output}")


if __name__ == "__main__":
    main()
