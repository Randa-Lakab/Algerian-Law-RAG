
"""Arabic text helpers shared by retrieval and the number checker."""
import re

# Arabic vowel marks, other combining marks, and tatweel.
_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")

_ARABIC_CHARACTERS = str.maketrans({
    "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
    "ى": "ي",
    # Persian keyboard variants
    "ک": "ك", "ی": "ي",
})

_AR_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789"
)


def normalize_ar(text: str, preserve_ta_marbuta: bool = False) -> str:
    """Normalize Arabic spelling while optionally preserving taa marbuta.

    Default behavior preserves compatibility with the number checker.
    Retrieval should use preserve_ta_marbuta=True.
    """
    text = _DIACRITICS.sub("", text)
    text = text.translate(_ARABIC_CHARACTERS)

    if not preserve_ta_marbuta:
        text = text.replace("ة", "ه")

    return text


def to_ascii_digits(text: str) -> str:
    """Convert Arabic and Persian digits to ASCII."""
    return text.translate(_AR_DIGITS)


def tokenize(text: str) -> list[str]:
    """Normalize text, lowercase, split and strip the definite article."""
    text = to_ascii_digits(
        normalize_ar(text, preserve_ta_marbuta=True)
    ).lower()

    tokens = re.findall(r"\w+", text)
    out = []

    for token in tokens:
        if token.startswith("ال") and len(token) > 4:
            token = token[2:]
        out.append(token)

    return out
