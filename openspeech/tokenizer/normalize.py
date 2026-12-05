"""Deterministic English text expansion applied before eSpeak at inference time.

eSpeak NG already expands most cardinals, ordinals and common titles. These
rules cover measured failures: currency order, year readings, street suffixes
read as "saint", and digit-grouped phone numbers. LJSpeech's normalized
transcripts are already spelled out, so training phones are unaffected (see
``tests/test_quality.py`` and experiment 003).
"""

import re

TEXT_NORMALIZER = "openspeech-en-expand/v2"

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
         "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
         "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_DIGITS = {str(i): _ONES[i] for i in range(10)}
_STREETS = {"St": "Street", "Ave": "Avenue", "Rd": "Road", "Blvd": "Boulevard", "Dr": "Drive",
            "Ln": "Lane", "Ct": "Court"}


def two_digit(value: int) -> str:
    if not 0 <= value < 100:
        raise ValueError("Expected 0-99")
    if value < 20:
        return _ONES[value]
    tens, ones = divmod(value, 10)
    return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")


def year_words(year: int) -> str:
    """1998 -> nineteen ninety-eight; 2000 -> two thousand; 2005 -> two thousand five; 2026 -> twenty twenty-six."""
    if not 1100 <= year <= 2099:
        raise ValueError("Year outside the supported reading range")
    high, low = divmod(year, 100)
    if year % 1000 == 0 or (2000 <= year < 2010):
        return "two thousand" + (f" {_ONES[low]}" if low else "")
    if low == 0:
        return f"{two_digit(high)} hundred"
    if low < 10:
        return f"{two_digit(high)} oh {_ONES[low]}"
    return f"{two_digit(high)} {two_digit(low)}"


def _currency(match: re.Match) -> str:
    dollars = int(match["dollars"].replace(",", ""))
    cents = int((match["cents"] or "0").ljust(2, "0")[:2])
    words = f"{dollars:,} dollar{'s' if dollars != 1 else ''}" if dollars or not cents else ""
    if cents:
        words += f"{' and ' if words else ''}{cents} cent{'s' if cents != 1 else ''}"
    return words


def _digit_groups(match: re.Match) -> str:
    """Spell each captured group digit by digit, with a comma pause between groups."""
    return ", ".join(" ".join(_DIGITS[d] for d in group) for group in match.groups() if group)


def expand_text(text: str) -> str:
    # "$5 million" reads as "5 million dollars", not "5 dollars million".
    text = re.sub(r"\$(\d[\d,]*(?:\.\d+)?) (thousand|million|billion|trillion)\b", r"\1 \2 dollars", text)
    text = re.sub(r"\$(?P<dollars>\d[\d,]*)(?:\.(?P<cents>\d{1,2}))?(?!\d|[.,]\d)\b", _currency, text)
    # Ten-digit numbers go first, otherwise only their last seven digits would be spelled out.
    text = re.sub(r"(?<![\d-])(?:(1)[ -])?(?:\((\d{3})\) ?|(\d{3})-)(\d{3})-(\d{4})(?![\d-])", _digit_groups, text)
    text = re.sub(r"\b(\d{3})[ -](\d{4})\b", _digit_groups, text)
    text = re.sub(r"(?<![\d,.$])\b(1[1-9]\d\d|20\d\d)\b(?!\d|,\d|\.\d)",
                  lambda m: year_words(int(m[1])), text)
    # A street suffix follows a capitalized name and precedes a lowercase word,
    # punctuation or the end of the text. Before another capitalized word
    # ("Bury St. Edmunds") the reading is ambiguous and eSpeak's default stays.
    text = re.sub(r"(?<![\w.])([A-Z][a-z]+) (St|Ave|Rd|Blvd|Ln|Ct)\.(?=( [a-z]| ?[,;:!?]|\s*$))",
                  lambda m: f"{m[1]} {_STREETS[m[2]]}{'' if m[3].strip() else '.'}", text)
    return text
