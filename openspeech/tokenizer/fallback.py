"""Rewrite a few eSpeak phones that a small training vocabulary may lack.

A phone is replaced only when it is unknown and every replacement phone is
known; otherwise it is left for the vocabulary to report as missing.
"""

from openspeech.tokenizer import Vocabulary

PHONE_FALLBACK = "english-ipa-aliases/v1"
ALIASES = {"n\u0329": ("\u0259", "n"), "a\u026a\u0259": ("a\u026a", "\u0259")}


def supported_phones(phones: list[str], vocabulary: Vocabulary) -> list[str]:
    result = []
    for index, phone in enumerate(phones):
        if phone in vocabulary.ids:
            result.append(phone)
            continue
        replacement = ALIASES.get(phone)
        if phone == "\u0294" and phones[index + 1:index + 2] == ["n\u0329"]:
            replacement = ("t",)
        if replacement and all(symbol in vocabulary.ids for symbol in replacement):
            result.extend(replacement)
        else:
            result.append(phone)
    return result
