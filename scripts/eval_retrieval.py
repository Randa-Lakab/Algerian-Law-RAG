"""Compare retrievers (BM25 vs pre-trained dense) with Recall@k and MRR, per question style.

  python scripts/eval_retrieval.py                 # BM25 only (no GPU, no downloads)
  python scripts/eval_retrieval.py --dense         # BM25 + BGE-M3
"""
import _common  # noqa: F401
import argparse, csv, os
from collections import defaultdict
from arag.data import load_passages, load_questions
from arag.metrics import mean, recall_at_k, reciprocal_rank
from arag.retrieval import BM25Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--passages", default="data/sample/passages.csv")
ap.add_argument("--questions", default="data/sample/questions.csv")
ap.add_argument("--dense", action="store_true")
ap.add_argument("--dense_model", default="BAAI/bge-m3")
ap.add_argument("--ks", type=int, nargs="+", default=[1, 3])
ap.add_argument("--out", default="results/retrieval_results.csv")
args = ap.parse_args()

passages = load_passages(args.passages)
questions = [q for q in load_questions(args.questions) if q.gold_ids]   # answerable only
retrievers = {"bm25": BM25Retriever(passages)}
if args.dense:
    from arag.retrieval import DenseRetriever
    retrievers["dense:" + args.dense_model] = DenseRetriever(passages, args.dense_model)

rows = []
for name, r in retrievers.items():
    groups = defaultdict(list)
    for q in questions:
        ranked = [p.passage_id for p, _ in r.retrieve(q.question, max(args.ks + [len(passages)]))]
        gold = set(q.gold_ids)
        res = {f"recall@{k}": recall_at_k(ranked, gold, k) for k in args.ks}
        res["mrr"] = reciprocal_rank(ranked, gold)
        for g in ("all", q.style):
            groups[g].append(res)
    for g, lst in groups.items():
        row = {"retriever": name, "subset": g, "n": len(lst)}
        row.update({m: round(mean([x[m] for x in lst]), 3) for m in lst[0]})
        rows.append(row)
        print(row)

os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
print("Wrote", args.out)
