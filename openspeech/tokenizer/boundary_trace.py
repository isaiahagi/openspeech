"""Find where a position in the text falls in the phone sequence of the whole sentence.

eSpeak pronounces words differently in context, so a boundary is only reported
when phonemizing the two sides separately yields the same IPA string.
"""

from collections.abc import Callable


def locate_boundary(text: str, offset: int, phonemize: Callable[[str], list[str]],
                    full: list[str]) -> tuple[int, str]:
    left, right = text[:offset].strip(), text[offset:].strip()
    if not left or not right:
        raise ValueError("Boundary must split nonempty text")
    before, after = phonemize(left), phonemize(right)
    if before + after == full:
        return len(before), "exact_tokens"
    if "".join(before + after) != "".join(full):
        raise ValueError("Clause pronunciation changes in context; no unambiguous phone boundary")
    target = sum(map(len, before))
    walked = 0
    for index, phone in enumerate(full, start=1):
        walked += len(phone)
        if walked == target and index < len(full):
            return index, "same_ipa_different_tokenization"
        if walked >= target:
            break
    raise ValueError("Clause boundary falls inside a phone token")
