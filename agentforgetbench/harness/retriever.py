"""Lightweight retrievers over embedding_text (no external deps).

Default for policy tables: BM25. Mem0-lite stack uses TF–IDF cosine as a
vector-style ablation so grain findings are not tied to BM25 ranking alone.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Protocol

from agentforgetbench.harness.memory import MemoryStore

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Retriever(Protocol):
    def retrieve(self, query: str, store: MemoryStore, k: int = 5) -> list[str]: ...


class BM25Retriever:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def retrieve(self, query: str, store: MemoryStore, k: int = 5) -> list[str]:
        docs = store.active()
        if not docs:
            return []

        tokenized_docs = [tokenize(d.embedding_text) for d in docs]
        doc_lens = [len(toks) or 1 for toks in tokenized_docs]
        df: Counter[str] = Counter()
        for toks in tokenized_docs:
            for term in set(toks):
                df[term] += 1

        n = len(docs)
        avgdl = sum(doc_lens) / max(n, 1)
        q_tokens = tokenize(query)

        scored: list[tuple[float, str]] = []
        for doc, toks, dl in zip(docs, tokenized_docs, doc_lens):
            score = self._score_doc(q_tokens, toks, dl, df, n, avgdl)
            scored.append((score, doc.record_id))

        scored.sort(key=lambda x: (-x[0], x[1]))
        # No term overlap ⇒ empty retrieval (SPEC §6.1 / §11.3: Stale@k skips).
        positive = [rid for score, rid in scored[:k] if score > 0]
        return positive

    def _score_doc(
        self,
        q_tokens: list[str],
        doc_tokens: list[str],
        dl: int,
        df: Counter[str],
        n: int,
        avgdl: float,
    ) -> float:
        if not doc_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        score = 0.0
        for term in q_tokens:
            if term not in tf:
                continue
            idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
            freq = tf[term]
            denom = freq + self.k1 * (1 - self.b + self.b * dl / avgdl)
            score += idf * (freq * (self.k1 + 1)) / denom
        return score


class TfidfCosineRetriever:
    """Bag-of-words TF–IDF cosine (Mem0/Letta-style vector retrieval stand-in).

    No neural embedding model — keeps the harness dependency-free while changing
    the ranking family away from BM25. Caches an inverted index on
    ``MemoryStore.revision`` so paper-scale runs stay tractable.
    """

    def __init__(self) -> None:
        self._cache_rev: int | None = None
        self._cache_store_id: int | None = None
        self._docs: list = []
        self._tokenized: list[list[str]] = []
        self._postings: dict[str, list[int]] = {}
        self._idf: dict[str, float] = {}

    def _ensure_index(self, store: MemoryStore) -> None:
        sid = id(store)
        if self._cache_store_id == sid and self._cache_rev == store.revision:
            return
        docs = store.active()
        tokenized = [tokenize(d.embedding_text) for d in docs]
        df: Counter[str] = Counter()
        postings: dict[str, list[int]] = {}
        for i, toks in enumerate(tokenized):
            for term in set(toks):
                df[term] += 1
                postings.setdefault(term, []).append(i)
        n = len(docs)
        self._docs = docs
        self._tokenized = tokenized
        self._postings = postings
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self._cache_store_id = sid
        self._cache_rev = store.revision

    def retrieve(self, query: str, store: MemoryStore, k: int = 5) -> list[str]:
        self._ensure_index(store)
        docs = self._docs
        if not docs:
            return []
        q_tokens = tokenize(query)
        if not q_tokens:
            return []
        idf = self._idf

        def vec(toks: list[str]) -> dict[str, float]:
            tf = Counter(toks)
            if not tf:
                return {}
            max_tf = max(tf.values())
            return {t: (c / max_tf) * idf[t] for t, c in tf.items() if t in idf}

        qv = vec(q_tokens)
        if not qv:
            return []
        q_norm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        cand: set[int] = set()
        for term in qv:
            cand.update(self._postings.get(term, ()))
        if not cand:
            return []
        scored: list[tuple[float, str]] = []
        for i in cand:
            dv = vec(self._tokenized[i])
            if not dv:
                continue
            dot = sum(qv[t] * dv[t] for t in qv if t in dv)
            if dot <= 0:
                continue
            d_norm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            scored.append((dot / (q_norm * d_norm), docs[i].record_id))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [rid for _, rid in scored[:k]]


def make_retriever(name: str = "bm25") -> Retriever:
    key = (name or "bm25").lower()
    if key in ("bm25", "default"):
        return BM25Retriever()
    if key in ("tfidf", "tfidf_cosine", "embedding", "vector"):
        return TfidfCosineRetriever()
    raise ValueError(f"unknown retriever: {name}")
