"""Faithfulness checker: numbers, durations and amounts in an answer must appear in the source.

Handles digits (Latin and Arabic-Indic) and common Arabic number words
(e.g. "خمسة عشر" = 15, "ثلاثين" = 30, "شهرين" = 2). Limitations: it only checks quantities,
not the rest of the meaning, and unusual spellings can be missed or can cause false alarms.
"""
import re
from typing import Iterable, Set

from .text_utils import normalize_ar, to_ascii_digits

_TEEN_UNITS = {"احد": 1, "احدي": 1, "اثنا": 2, "اثني": 2, "اثنتا": 2, "اثنتي": 2,
               "ثلاثه": 3, "ثلاث": 3, "اربعه": 4, "اربع": 4, "خمسه": 5, "خمس": 5,
               "سته": 6, "ست": 6, "سبعه": 7, "سبع": 7, "ثمانيه": 8, "ثماني": 8, "ثمان": 8,
               "تسعه": 9, "تسع": 9}
_TEEN_RE = re.compile(r"(?<!\S)[وبلف]?(" + "|".join(sorted(_TEEN_UNITS, key=len, reverse=True)) +
                      r")\s+(?:عشره|عشر)(?!\S)")

_TENS = {"عشرون": 20, "عشرين": 20, "ثلاثون": 30, "ثلاثين": 30, "اربعون": 40, "اربعين": 40,
         "خمسون": 50, "خمسين": 50, "ستون": 60, "ستين": 60, "سبعون": 70, "سبعين": 70,
         "ثمانون": 80, "ثمانين": 80, "تسعون": 90, "تسعين": 90, "مائه": 100, "مئه": 100,
         "مائتان": 200, "مائتين": 200}
_DUAL = {"شهرين": 2, "شهران": 2, "يومين": 2, "يومان": 2, "سنتين": 2, "سنتان": 2,
         "عامين": 2, "عامان": 2, "اسبوعين": 2, "اسبوعان": 2}
_UNITS = {"واحد": 1, "واحده": 1, "اثنان": 2, "اثنين": 2, "ثلاثه": 3, "اربعه": 4, "خمسه": 5,
          "سته": 6, "سبعه": 7, "ثمانيه": 8, "تسعه": 9, "عشره": 10}
_WORDS = {**_TENS, **_DUAL, **_UNITS}


# "p001" / "P01", bare or bracketed: the labels the pipeline puts in front of passages
_PASSAGE_ID = re.compile(r"(?<![A-Za-z0-9])[Pp]\d+(?![A-Za-z0-9])")


def strip_citations(text: str, ids: Iterable[str] = ()) -> str:
    """Remove passage citations so that their digits are not read as quantities.

    Ids in another format are removed only when bracketed, so a plain number is never dropped.
    """
    ids = [i for i in ids if i]
    if ids:
        known = "|".join(map(re.escape, sorted(ids, key=len, reverse=True)))
        text = re.sub(rf"\[\s*(?:{known})(?:\s*[,;،]\s*(?:{known}))*\s*\]", " ", text)
    return _PASSAGE_ID.sub(" ", text)


def extract_numbers(text: str) -> Set[int]:
    t = to_ascii_digits(normalize_ar(text))
    t = _TEEN_RE.sub(lambda m: f" {10 + _TEEN_UNITS[m.group(1)]} ", t)
    found = {int(x) for x in re.findall(r"\d+", t)}
    for tok in re.findall(r"\w+", t):
        if tok in _WORDS:
            found.add(_WORDS[tok])
        elif len(tok) > 3 and tok[0] in "وبلف" and tok[1:] in _WORDS:
            found.add(_WORDS[tok[1:]])
    return found


def unsupported_numbers(answer: str, context: str, ids: Iterable[str] = ()) -> Set[int]:
    """Numbers that appear in the answer but not in the source passage(s)."""
    return extract_numbers(strip_citations(answer, ids)) - extract_numbers(context)


def numbers_not_in_gold(answer: str, gold_text: str, question: str = "",
                        ids: Iterable[str] = ()) -> Set[int]:
    """Numbers in an answer found neither in the gold passage(s) nor in the question.

    The reference does not depend on what was retrieved, so LLM-alone and RAG can be compared.
    """
    return extract_numbers(strip_citations(answer, ids)) - extract_numbers(gold_text) - extract_numbers(question)
