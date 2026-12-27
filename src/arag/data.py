"""CSV loaders. Formats are documented in data/README.md."""
import csv
from dataclasses import dataclass
from typing import List


@dataclass
class Passage:
    passage_id: str
    doc_id: str
    article: str
    text: str


@dataclass
class Question:
    qid: str
    question: str
    style: str               # "msa" or "darija"
    gold_ids: List[str]      # empty list = unanswerable from the corpus


def load_passages(path: str) -> List[Passage]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [Passage(r["passage_id"], r.get("doc_id", ""), r.get("article", ""), r["text"])
                for r in csv.DictReader(f)]


def load_questions(path: str) -> List[Question]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return [Question(r["qid"], r["question"], r.get("style", ""),
                     [g for g in (r.get("gold_passage_ids") or "").split(";") if g.strip()])
            for r in rows]
