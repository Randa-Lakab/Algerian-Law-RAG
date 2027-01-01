"""RAG pipeline: retrieve -> answer from the retrieved text only -> verify numbers -> cite sources."""
from typing import Dict

from . import prompts
from .checker import unsupported_numbers


class RAGPipeline:
    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm

    def answer(self, question: str, k: int = 1, use_retrieval: bool = True) -> Dict:
        if not use_retrieval:   # baseline: LLM alone
            ans = self.llm.chat([{"role": "system", "content": prompts.SYSTEM_ALONE},
                                 {"role": "user", "content": question}])
            return {"answer": ans, "sources": [], "unsupported_numbers": [],   # no source to check against
                    "abstained": prompts.ABSTAIN_PHRASE in ans, "needs_review": True}
        hits = self.retriever.retrieve(question, k)
        context = "\n".join(f"[{p.passage_id}] {p.text}" for p, _ in hits)
        ans = self.llm.chat([{"role": "system", "content": prompts.SYSTEM_RAG},
                             {"role": "user", "content": prompts.rag_user_message(context, question)}])
        bad = sorted(unsupported_numbers(ans, " ".join(p.text for p, _ in hits),
                                         [p.passage_id for p, _ in hits]))
        abstained = prompts.ABSTAIN_PHRASE in ans
        return {"answer": ans, "sources": [(p.passage_id, p.text) for p, _ in hits],
                "unsupported_numbers": bad, "abstained": abstained,
                "needs_review": bool(bad)}
