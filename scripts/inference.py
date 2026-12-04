"""Synthesize WAV audio from trained OpenSpeech and a compatible HiFi-GAN generator."""

import argparse
from pathlib import Path

import torch

from openspeech.audio.wav import write_wav
from openspeech.config import AudioConfig, ModelConfig
from openspeech.models import OpenSpeech
from openspeech.tokenizer import EnglishPhonemizer, SILENCE, Vocabulary
from openspeech.tokenizer.pauses import insert_silence, punctuation_boundaries
from openspeech.training.checkpoint import load_checkpoint
from openspeech.vocoder.hifigan import HiFiGAN


def prepare_input(text: str, phonemize: EnglishPhonemizer, vocabulary: Vocabulary,
                  max_phonemes: int, *, punctuation_pauses: bool = False) -> list[int]:
    phones = phonemize(text)
    if len(phones) + 2 > max_phonemes:
        raise ValueError("Text exceeds the phone limit; split it into shorter passages")
    if punctuation_pauses:
        breaks = punctuation_boundaries(text, phonemize, phones)
        if len(phones) + 2 + len(breaks) <= max_phonemes:
            phones = insert_silence(phones, breaks)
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
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    for label, path in (("Trained acoustic checkpoint", args.checkpoint),
                        ("HiFi-GAN weights", args.vocoder_checkpoint),
                        ("HiFi-GAN config", args.vocoder_config)):
        if not path.is_file():
            parser.error(f"{label} missing: {path}")
    torch.set_num_threads(args.cpu_threads)
    state = load_checkpoint(args.checkpoint)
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
    mel = model(torch.tensor([ids]), torch.tensor([len(ids)]))["mel"][0]
    vocoder = HiFiGAN(args.vocoder_checkpoint, args.vocoder_config, audio)
    write_wav(args.output, vocoder.synthesize(mel), audio.sample_rate)


if __name__ == "__main__":
    main()
