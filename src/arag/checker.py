"""Faithfulness checker: numbers, durations and amounts in an answer must appear in the source.

Handles digits (Latin and Arabic-Indic) and Arabic number words, including compounds
("خمسة وعشرين" = 25, "مائة وخمسون" = 150, "خمسة آلاف" = 5000, "20 مليون" = 20000000).
Limitations: it only checks quantities, not units or the rest of the meaning. Fractions ("نصف مليون"),
ordinals and number words written with "ال" are not read. Words such as "ست" or "سبع" can be
ambiguous and cause false alarms.
"""
import re
from typing import Iterable, Set

from .text_utils import normalize_ar, to_ascii_digits

# "p001" / "P01", bare or bracketed: the labels the pipeline puts in front of passages
_PASSAGE_ID = re.compile(r"(?<![A-Za-z0-9])[Pp]\d+(?![A-Za-z0-9])")


# All keys are written as normalize_ar() leaves them (ا for أإآ, ه for ة).
_UNITS = {"واحد": 1, "واحده": 1, "اثنان": 2, "اثنين": 2, "اثنتان": 2, "اثنتين": 2,
          "ثلاثه": 3, "ثلاث": 3, "اربعه": 4, "اربع": 4, "خمسه": 5, "خمس": 5, "سته": 6, "ست": 6,
          "سبعه": 7, "سبع": 7, "ثمانيه": 8, "ثماني": 8, "ثمان": 8, "تسعه": 9, "تسع": 9,
          "عشره": 10, "عشر": 10}
_TEEN_FIRST = {**{w: v for w, v in _UNITS.items() if 3 <= v <= 9},
               "احد": 1, "احدي": 1, "اثنا": 2, "اثني": 2, "اثنتا": 2, "اثنتي": 2}
_TENS = {w + end: v for w, v in {"عشر": 20, "ثلاث": 30, "اربع": 40, "خمس": 50, "ست": 60,
                                 "سبع": 70, "ثمان": 80, "تسع": 90}.items() for end in ("ون", "ين")}
_HUNDRED = ("مائه", "مئه")
_HUNDREDS = {stem + h: v * 100 for stem, v in {"ثلاث": 3, "اربع": 4, "خمس": 5, "ست": 6, "سبع": 7,
                                               "ثمان": 8, "ثماني": 8, "تسع": 9}.items() for h in _HUNDRED}
_HUNDREDS.update({"مائه": 100, "مئه": 100, "مائتان": 200, "مائتين": 200, "مئتان": 200, "مئتين": 200})
_SCALES = {"الف": 10**3, "الاف": 10**3, "الفا": 10**3, "مليون": 10**6, "ملايين": 10**6,
           "مليونا": 10**6, "مليار": 10**9, "ملايير": 10**9, "مليارا": 10**9}
_DUAL_SCALES = {"الفان": 2000, "الفين": 2000, "مليونان": 2 * 10**6, "مليونين": 2 * 10**6,
                "ملياران": 2 * 10**9, "مليارين": 2 * 10**9}
_DUAL = {"شهرين": 2, "شهران": 2, "يومين": 2, "يومان": 2, "سنتين": 2, "سنتان": 2,
         "عامين": 2, "عامان": 2, "اسبوعين": 2, "اسبوعان": 2}
_NUMBER_WORDS = {*_UNITS, *_TEEN_FIRST, *_TENS, *_HUNDREDS, *_SCALES, *_DUAL_SCALES}


def _split_prefix(token: str):
    """("و", "عشرين") for "وعشرين"; prefixes are only removed in front of a number word."""
    if token not in _NUMBER_WORDS and token not in _DUAL and len(token) > 2 and token[0] in "وبلف":
        if token[1:] in _NUMBER_WORDS or token[1:] in _DUAL:
            return token[0], token[1:]
    return "", token


def _parse_segment(tokens) -> Set[int]:
    """Read the numbers in a stretch of text that contains no punctuation."""
    found: Set[int] = set()
    total = current = 0
    active = joined = False          # a number is being built / a standalone "و" was just read

    def close():
        nonlocal total, current, active
        if active:
            found.add(total + current)
        total = current = 0
        active = False

    i = 0
    while i < len(tokens):
        if tokens[i] == "و":
            joined, i = True, i + 1
            continue
        prefix, word = _split_prefix(tokens[i])
        link = joined or prefix == "و"
        joined = False
        following = tokens[i + 1] if i + 1 < len(tokens) else ""
        if word.isdigit():
            close()
            current, active = int(word), True
        elif word in _TEEN_FIRST and following in ("عشر", "عشره"):
            if not (active and link and current % 100 == 0):
                close()
            current, active, i = current + 10 + _TEEN_FIRST[word], True, i + 1
        elif word in _SCALES:
            current = current or 1
            total, current, active = total + current * _SCALES[word], 0, True
        elif word in _DUAL_SCALES:
            if not link:
                close()
            total, current, active = total + _DUAL_SCALES[word], 0, True
        elif word in _HUNDRED and active and not link and 3 <= current <= 9:
            current *= 100                                  # "ثلاث مائة"
        elif word in _HUNDREDS:
            if not (active and link and current == 0):
                close()
            current, active = current + _HUNDREDS[word], True
        elif word in _TENS:                                 # "خمسة وعشرين"
            if not (active and link and current % 100 < 10):
                close()
            current, active = current + _TENS[word], True
        elif word in _UNITS:
            if not (active and link and current % 100 == 0):
                close()
            current, active = current + _UNITS[word], True
        else:
            close()
            if word in _DUAL:
                found.add(_DUAL[word])
        i += 1
    close()
    return found


def extract_numbers(text: str) -> Set[int]:
    t = to_ascii_digits(normalize_ar(text))
    t = re.sub(r"(?<=\d)[.,\u066c\u00a0\u202f](?=\d{3}(?!\d))", "", t)   # 5.000 -> 5000
    t = re.sub(r"(?<=\d)(?=[^\W\d])|(?<=[^\W\d])(?=\d)", " ", t)           # "و20" -> "و 20"
    found: Set[int] = set()
    for segment in re.split(r"[^\w\s]+|\n", t):
        found |= _parse_segment(segment.split())
    return found


def strip_citations(text: str, ids: Iterable[str] = ()) -> str:
    """Remove passage citations so that their digits are not read as quantities.

    Ids in another format are removed only when bracketed, so a plain number is never dropped.
    """
    ids = [i for i in ids if i]
    if ids:
        known = "|".join(map(re.escape, sorted(ids, key=len, reverse=True)))
        text = re.sub(rf"\[\s*(?:{known})(?:\s*[,;،]\s*(?:{known}))*\s*\]", " ", text)
    return _PASSAGE_ID.sub(" ", text)


def unsupported_numbers(answer: str, context: str, ids: Iterable[str] = ()) -> Set[int]:
    """Numbers that appear in the answer but not in the source passage(s)."""
    return extract_numbers(strip_citations(answer, ids)) - extract_numbers(context)


def numbers_not_in_gold(answer: str, gold_text: str, question: str = "",
                        ids: Iterable[str] = ()) -> Set[int]:
    """Numbers in an answer found neither in the gold passage(s) nor in the question.

    The reference does not depend on what was retrieved, so LLM-alone and RAG can be compared.
    """
    return extract_numbers(strip_citations(answer, ids)) - extract_numbers(gold_text) - extract_numbers(question)
