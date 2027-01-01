"""Run all answer-generation settings on the question set and save one CSV for annotation/evaluation.

Settings: llm_alone (no retrieval), rag_k1, rag_k2, rag_k3.
  python scripts/run_generation.py --retriever dense --model Qwen/Qwen2.5-1.5B-Instruct
Then fill the empty `human_label` column (correct / wrong / abstained) for the rows you evaluate by hand.
"""
import _common  # noqa: F401
import argparse, csv, json, os, platform
from arag.checker import numbers_not_in_gold
from arag.data import load_passages, load_questions
from arag.pipeline import RAGPipeline
from arag.retrieval import BM25Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--passages", default="data/sample/passages.csv")
ap.add_argument("--questions", default="data/sample/questions.csv")
ap.add_argument("--retriever", choices=["bm25", "dense"], default="dense")
ap.add_argument("--dense_model", default="BAAI/bge-m3")
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
ap.add_argument("--settings", nargs="+", default=["llm_alone", "rag_k1", "rag_k2", "rag_k3"])
ap.add_argument("--out", default="results/generation_results.csv")
args = ap.parse_args()

passages = load_passages(args.passages)
questions = load_questions(args.questions)
if args.retriever == "dense":
    from arag.retrieval import DenseRetriever
    retriever = DenseRetriever(passages, args.dense_model)
else:
    retriever = BM25Retriever(passages)
from arag.generation import LLM
pipe = RAGPipeline(retriever, LLM(args.model))

text_by_id = {p.passage_id: p.text for p in passages}
rows = []
for q in questions:
    gold_text = " ".join(text_by_id[g] for g in q.gold_ids)
    for s in args.settings:
        if s == "llm_alone":
            r = pipe.answer(q.question, use_retrieval=False)
        else:
            r = pipe.answer(q.question, k=int(s.split("_k")[1]))
        rows.append({"qid": q.qid, "style": q.style, "question": q.question, "setting": s,
                     "answer": r["answer"], "sources": ";".join(pid for pid, _ in r["sources"]),
                     "gold": ";".join(q.gold_ids), "abstained": int(r["abstained"]),
                     "unsupported_numbers": ";".join(map(str, r["unsupported_numbers"])),
                     "needs_review": int(r["needs_review"]),
                     "numbers_not_in_gold": ";".join(map(str, sorted(numbers_not_in_gold(r["answer"], gold_text, q.question, text_by_id)))),
                     "human_label": "", "notes": ""})
        print(q.qid, s, "->", r["answer"][:80].replace("\n", " "))

os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
with open(args.out.replace(".csv", "_run_info.json"), "w", encoding="utf-8") as f:
    json.dump({"args": vars(args), "python": platform.python_version()}, f, ensure_ascii=False, indent=2)
print("Wrote", args.out)
