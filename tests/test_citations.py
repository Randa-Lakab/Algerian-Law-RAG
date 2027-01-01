from arag.checker import numbers_not_in_gold, unsupported_numbers

SOURCE = "يمكن تقديم طعن في أجل شهرين."


def test_cited_passage_ids_are_not_numbers():
    for answer in ("المدة شهران [P01]", "المدة شهران [p001, p002]", "حسب p001 المدة شهران"):
        assert unsupported_numbers(answer, SOURCE) == set(), answer
        assert numbers_not_in_gold(answer, SOURCE) == set(), answer


def test_other_id_formats_are_removed_only_when_bracketed():
    assert unsupported_numbers("المدة شهران [doc-7]", SOURCE, ["doc-7"]) == set()
    assert unsupported_numbers("المدة 7 أيام [7]", SOURCE, ["7"]) == {7}


def test_real_wrong_numbers_are_still_flagged():
    assert unsupported_numbers("المدة 9 أشهر [p001]", SOURCE, ["p001"]) == {9}
