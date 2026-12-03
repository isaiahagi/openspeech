"""Shared English text frontend and serialized phone vocabulary."""

import re
import unicodedata
from pathlib import Path

PAD = "<pad>"
SILENCE = "<sil>"
FRONTEND = "espeak:en-us/ipa-nfc/unstressed/v1"


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(str.maketrans({
        "’": "'", "‘": "'", "“": '"', "”": '"', "—": " ", "–": " ",
    }))
    return re.sub(r"\s+", " ", text).strip()


class EnglishPhonemizer:
    def __init__(self, espeak_library: str | None = None, expand: bool = False):
        """``expand`` applies inference-time number/currency/street expansion before eSpeak."""
        self.expand = expand
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
        from phonemizer.separator import Separator

        if espeak_library:
            EspeakWrapper.set_library(espeak_library)
        else:
            try:
                import espeakng_loader
            except ImportError:
                pass  # Discover a system installation when the optional wheel is absent.
            else:
                EspeakWrapper.set_library(espeakng_loader.get_library_path())
                EspeakWrapper.set_data_path(Path(espeakng_loader.get_data_path()))
        self.backend = EspeakBackend("en-us", with_stress=False, preserve_punctuation=False,
                                     language_switch="remove-flags", words_mismatch="ignore")
        self.separator = Separator(phone=" ", word="|")

    def __call__(self, text: str) -> list[str]:
        normalized = normalize_text(text)
        if self.expand:
            from openspeech.tokenizer.normalize import expand_text
            normalized = expand_text(normalized)
        if not normalized:
            raise ValueError("Text must not be empty")
        result = self.backend.phonemize([normalized], separator=self.separator, strip=True)[0]
        phones = unicodedata.normalize("NFC", result).replace("|", " ").split()
        if not phones:
            raise ValueError("Text produced no phonemes")
        return phones


class Vocabulary:
    def __init__(self, symbols: list[str]):
        if symbols[:2] != [PAD, SILENCE] or len(set(symbols)) != len(symbols):
            raise ValueError("Vocabulary must start with <pad>, <sil> and contain unique tokens")
        self.symbols = tuple(symbols)
        self.ids = {symbol: index for index, symbol in enumerate(self.symbols)}

    def encode(self, phones: list[str]) -> list[int]:
        unknown = sorted(set(phones) - self.ids.keys())
        if unknown:
            raise ValueError(f"Phones missing from the training vocabulary: {', '.join(unknown)}")
        return [self.ids[phone] for phone in phones]
