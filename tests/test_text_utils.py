
from arag.text_utils import normalize_ar, tokenize, to_ascii_digits


def test_normalize_alef_variants_and_diacritics():
    assert normalize_ar(
        "أَحْمَد إِبْرَاهِيم آدَم ٱلْكِتَاب"
    ) == "احمد ابراهيم ادم الكتاب"


def test_normalize_extended_combining_marks():
    assert normalize_ar("ا\u0654") == "ا"


def test_remove_tatweel():
    assert normalize_ar("القــــانون") == "القانون"


def test_normalize_persian_keyboard_variants():
    assert normalize_ar("کاتب یوم") == "كاتب يوم"


def test_preserve_taa_marbuta_for_retrieval():
    assert normalize_ar(
        "إقامة", preserve_ta_marbuta=True
    ) == "اقامة"

    assert tokenize("الإقامة") == ["اقامة"]


def test_default_taa_marbuta_behavior_remains_compatible():
    assert normalize_ar("إقامة") == "اقامه"


def test_convert_arabic_and_persian_digits():
    assert to_ascii_digits("١٢٣ ۱۲۳") == "123 123"
