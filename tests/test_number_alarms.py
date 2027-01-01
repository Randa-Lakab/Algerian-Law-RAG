from arag.checker import numbers_not_in_gold
from arag.metrics import summarize_generation
from arag.pipeline import RAGPipeline


class FakeLLM:
    def chat(self, messages):
        return "المدة 5 أيام."


def row(gold, alarm):
    return {"gold": gold, "numbers_not_in_gold": alarm, "abstained": "0", "human_label": ""}


def test_llm_alone_is_not_flagged_against_an_empty_source():
    result = RAGPipeline(None, FakeLLM()).answer("سؤال", use_retrieval=False)
    assert result["unsupported_numbers"] == []
    assert result["needs_review"] is True


def test_correct_numbers_are_accepted_and_wrong_ones_flagged():
    gold = "يصرح بالمولود في أجل خمسة أيام."
    assert numbers_not_in_gold("خلال 5 أيام", gold) == set()
    assert numbers_not_in_gold("خلال 9 أيام", gold) == {9}
    assert numbers_not_in_gold("نعم، 48 ساعة", gold, "هل لدي 48 ساعة؟") == set()


def test_alarm_rate_ignores_unanswerable_questions():
    summary = summarize_generation([row("p001", "9"), row("p002", ""), row("", "3")])
    assert summary["gold_n"] == 2
    assert summary["gold_alarm"] == 50.0
    assert summarize_generation([row("", "3")])["gold_alarm"] is None
