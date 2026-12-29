from arag.checker import extract_numbers, unsupported_numbers


def test_digits_and_arabic_digits():
    assert extract_numbers("خلال 30 يومًا") == {30}
    assert extract_numbers("خلال ٣٠ يومًا") == {30}


def test_number_words():
    assert extract_numbers("في أجل شهرين") == {2}
    assert extract_numbers("بخمسة عشر يومًا") == {15}
    assert extract_numbers("ثلاثين يومًا") == {30}
    assert extract_numbers("اثني عشر شهرًا") == {12}


def test_words_equal_digits():
    assert extract_numbers("ثلاثين يومًا") == extract_numbers("30 يومًا")


def test_unsupported_detected():
    ctx = "يمكن تقديم طعن في أجل شهرين ابتداءً من تاريخ التبليغ"
    bad = "المدة هي 6 أشهر + 5 أيام"
    assert unsupported_numbers(bad, ctx) == {6, 5}


def test_supported_ok():
    ctx = "يمكن تقديم طعن في أجل شهرين"
    assert unsupported_numbers("المدة شهران", ctx) == set()
    assert unsupported_numbers("المدة 2 أشهر", ctx) == set()
