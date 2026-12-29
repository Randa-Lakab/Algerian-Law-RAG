"""Small web demo: ask a question, get a short answer, the source passage, and a number-check warning.

  python scripts/demo_gradio.py --retriever dense
Deploy on Hugging Face Spaces by copying src/, data/ and this file (set app_file to demo_gradio.py).
"""
import _common  # noqa: F401
import argparse
import gradio as gr
from arag.data import load_passages
from arag.generation import LLM
from arag.pipeline import RAGPipeline
from arag.retrieval import BM25Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--passages", default="data/sample/passages.csv")
ap.add_argument("--retriever", choices=["bm25", "dense"], default="dense")
ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
args = ap.parse_args()

passages = load_passages(args.passages)
if args.retriever == "dense":
    from arag.retrieval import DenseRetriever
    retriever = DenseRetriever(passages)
else:
    retriever = BM25Retriever(passages)
pipe = RAGPipeline(retriever, LLM(args.model))

DISCLAIMER = "⚠️ أداة بحثية لشرح النصوص الإدارية وليست استشارة قانونية. راجع النص الرسمي والجهة المختصة."


def ask(q):
    r = pipe.answer(q, k=1)
    src = "\n".join(f"[{pid}] {t}" for pid, t in r["sources"]) or "—"
    warn = ("⚠️ أرقام غير موجودة في المصدر: " + ", ".join(map(str, r["unsupported_numbers"]))
            if r["needs_review"] else "✅ لا توجد أرقام غير مدعومة بالمصدر")
    return r["answer"], src, warn


gr.Interface(ask, gr.Textbox(label="سؤالك (فصحى أو دارجة)"),
             [gr.Textbox(label="الجواب"), gr.Textbox(label="النص المصدر"), gr.Textbox(label="فحص الأرقام")],
             title="مساعد النصوص الإدارية الجزائرية (RAG)", description=DISCLAIMER).launch()
