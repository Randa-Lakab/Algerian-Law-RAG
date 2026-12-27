"""Retrievers. No training anywhere: BM25 (lexical baseline) and a pre-trained dense encoder."""
import math
from collections import Counter
from typing import List, Tuple

from .data import Passage
from .text_utils import tokenize


class BM25Retriever:
    """Small dependency-free BM25 (baseline)."""

    def __init__(self, passages: List[Passage], k1: float = 1.5, b: float = 0.75):
        self.passages = passages
        self.k1, self.b = k1, b
        self.docs = [tokenize(p.text) for p in passages]
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(self.N, 1)
        df = Counter(t for d in self.docs for t in set(d))
        self.idf = {t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()}
        self.tfs = [Counter(d) for d in self.docs]

    def _score(self, q_tokens, i):
        dl = len(self.docs[i])
        s = 0.0
        for t in q_tokens:
            if t not in self.idf:
                continue
            tf = self.tfs[i].get(t, 0)
            s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
        return s

    def retrieve(self, query: str, k: int = 1) -> List[Tuple[Passage, float]]:
        q = tokenize(query)
        scores = sorted(((self._score(q, i), i) for i in range(self.N)), reverse=True)[:k]
        return [(self.passages[i], s) for s, i in scores]


class DenseRetriever:
    """Pre-trained multilingual embedding model (default BAAI/bge-m3), used as-is."""

    def __init__(self, passages: List[Passage], model_name: str = "BAAI/bge-m3"):
        from sentence_transformers import SentenceTransformer  # lazy import
        self.passages = passages
        self.model = SentenceTransformer(model_name)
        self.emb = self.model.encode([p.text for p in passages], normalize_embeddings=True,
                                     convert_to_tensor=True)

    def retrieve(self, query: str, k: int = 1) -> List[Tuple[Passage, float]]:
        from sentence_transformers import util
        qv = self.model.encode(query, normalize_embeddings=True, convert_to_tensor=True)
        hits = util.semantic_search(qv, self.emb, top_k=k)[0]
        return [(self.passages[h["corpus_id"]], float(h["score"])) for h in hits]
