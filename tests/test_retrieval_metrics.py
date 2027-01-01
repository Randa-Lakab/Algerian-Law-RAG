import os
from arag.data import load_passages, load_questions
from arag.metrics import recall_at_k, reciprocal_rank
from arag.retrieval import BM25Retriever

ROOT = os.path.dirname(os.path.dirname(__file__))
P = load_passages(os.path.join(ROOT, "data/sample/passages.csv"))
Q = load_questions(os.path.join(ROOT, "data/sample/questions.csv"))


def test_loaders():
    assert len(P) == 30 and len(Q) == 20
    assert any(not q.gold_ids for q in Q)          # unanswerable questions exist


def test_bm25_finds_passage_with_lexical_overlap():
    r = BM25Retriever(P)
    top = r.retrieve("شهادة الإقامة بطاقة التعريف", 1)[0][0]
    assert top.passage_id == "p002"


def test_bm25_vocabulary_gap_is_a_known_weakness():
    # "الاعتراض" (question) vs "طعن" (passage): no shared word, so BM25 cannot rank p001 first.
    # This is the kind of failure the dense retriever is expected to fix; keep it as documented behaviour.
    r = BM25Retriever(P)
    top = r.retrieve("كم مدة الاعتراض على القرار الإداري؟", 1)[0][0]
    assert top.passage_id != "p001"


def test_metrics():
    assert recall_at_k(["a", "b"], {"b"}, 1) == 0.0
    assert recall_at_k(["a", "b"], {"b"}, 2) == 1.0
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
