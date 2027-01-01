from pathlib import Path

from arag.data import load_passages, load_questions

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


def test_sample_questions_match_passages():
    ids = {p.passage_id for p in load_passages(SAMPLE / "passages.csv")}
    questions = load_questions(SAMPLE / "questions.csv")
    assert len({q.qid for q in questions}) == len(questions)
    assert {q.style for q in questions} == {"msa", "darija"}
    assert all(set(q.gold_ids) <= ids for q in questions)
    assert any(not q.gold_ids for q in questions)
