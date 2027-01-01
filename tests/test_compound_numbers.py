import pytest

from arag.checker import extract_numbers, unsupported_numbers


@pytest.mark.parametrize("text, expected", [
    ("خمسة وعشرين يوما", {25}),
    ("خمسة و عشرين يوما", {25}),
    ("خمسة عشر يوما", {15}),
    ("مائة وخمسون دينارا", {150}),
    ("ثلاث مائة وخمسة وعشرين", {325}),
    ("خمسة آلاف دينار", {5000}),
    ("خمسة وعشرين ألف دينار", {25000}),
    ("ألف وخمسمائة", {1500}),
    ("ألفين دينار", {2000}),
    ("مليون دينار", {1000000}),
    ("20 مليون", {20000000}),
    ("غرامة قدرها 5.000 دج", {5000}),
    ("ثلاث سنوات", {3}),
    ("بين خمسة وعشرة أيام", {5, 10}),
    ("خلال شهرين، وخمسة أيام", {2, 5}),
])
def test_extract_numbers(text, expected):
    assert extract_numbers(text) == expected


def test_compound_numbers_are_compared_as_one_value():
    source = "تمنح مهلة خمسة وعشرين يوما."
    assert unsupported_numbers("المهلة 25 يوما", source) == set()
    assert unsupported_numbers("المهلة 20 يوما", source) == {20}
