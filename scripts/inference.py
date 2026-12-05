"""Synthesize WAV audio from trained OpenSpeech and a compatible HiFi-GAN generator."""

import argparse
from pathlib import Path

import torch

from benchmarks.common import sha256_file
from openspeech.audio.wav import write_wav
from openspeech.config import AudioConfig, ModelConfig
from openspeech.models import OpenSpeech
from openspeech.tokenizer import EnglishPhonemizer, SILENCE, Vocabulary
from openspeech.tokenizer.fallback import supported_phones
from openspeech.tokenizer.pauses import insert_silence, punctuation_boundaries
from openspeech.training.checkpoint import load_checkpoint
from openspeech.vocoder.hifigan import HiFiGAN
from openspeech.vocoder.mel_adapter import MelAdapter
from openspeech.vocoder.mel_postfilter import MelPostfilter


def prepare_input(text: str, phonemize: EnglishPhonemizer, vocabulary: Vocabulary,
                  max_phonemes: int, *, punctuation_pauses: bool = False) -> list[int]:
    phones = phonemize(text)
    breaks = []
    if punctuation_pauses:
        breaks = punctuation_boundaries(text, phonemize, phones)
    if breaks:
        paused = supported_phones(insert_silence(phones, breaks), vocabulary)
        if len(paused) + 2 <= max_phonemes:
            return vocabulary.encode([SILENCE, *paused, SILENCE])
    phones = supported_phones(phones, vocabulary)
    if len(phones) + 2 > max_phonemes:
        raise ValueError("Text exceeds the phone limit; split it into shorter passages")
    return vocabulary.encode([SILENCE, *phones, SILENCE])


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/latest.pt"))
    parser.add_argument("--vocoder-checkpoint", type=Path, default=Path("checkpoints/hifigan/generator_v1"))
    parser.add_argument("--vocoder-config", type=Path, default=Path("checkpoints/hifigan/config_v1.json"))
    parser.add_argument("--espeak-library")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--punctuation-pauses", action="store_true", help="Try learned pauses at clause boundaries")
    corrections = parser.add_mutually_exclusive_group()
    corrections.add_argument("--mel-adapter", type=Path)
    corrections.add_argument("--mel-postfilter", type=Path)
    parser.add_argument("--adapter-strength", type=float, default=0.5)
    parser.add_argument("--speaking-rate", type=float, default=1.0, help="Duration multiplier control (0.75–1.25)")
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    if not 0.75 <= args.speaking_rate <= 1.25:
        parser.error("--speaking-rate must be between 0.75 and 1.25")
    if not 0 < args.adapter_strength <= 1:
        parser.error("--adapter-strength must be in (0, 1]")
    for label, path in (("Trained acoustic checkpoint", args.checkpoint),
                        ("HiFi-GAN weights", args.vocoder_checkpoint),
                        ("HiFi-GAN config", args.vocoder_config),
                        ("Mel adapter", args.mel_adapter), ("Mel postfilter", args.mel_postfilter)):
        if path is not None and not path.is_file():
            parser.error(f"{label} missing: {path}")
    torch.set_num_threads(args.cpu_threads)
    try:
        state = load_checkpoint(args.checkpoint)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    audio = AudioConfig(**state["config"]["audio"])
    config = ModelConfig(**state["config"]["model"])
    vocabulary = Vocabulary(state["vocabulary"])
    model = OpenSpeech(config, len(vocabulary.symbols), audio.n_mels)
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    del state

    phonemize = EnglishPhonemizer(args.espeak_library, expand=True)
    try:
        ids = prepare_input(args.text, phonemize, vocabulary, config.max_phonemes,
                            punctuation_pauses=args.punctuation_pauses)
    except ValueError as error:
        parser.error(str(error))
    mel = model(torch.tensor([ids]), torch.tensor([len(ids)]), speaking_rate=args.speaking_rate)["mel"][0]
    if args.mel_adapter:
        adapter = MelAdapter.load(args.mel_adapter, audio.n_mels, sha256_file(args.checkpoint), args.adapter_strength)
        mel = adapter(mel)
    if args.mel_postfilter:
        postfilter = MelPostfilter.load(args.mel_postfilter, audio.n_mels, sha256_file(args.checkpoint))
        mel = postfilter(mel)
    vocoder = HiFiGAN(args.vocoder_checkpoint, args.vocoder_config, audio)
    write_wav(args.output, vocoder.synthesize(mel), audio.sample_rate)


if __name__ == "__main__":
    main()
