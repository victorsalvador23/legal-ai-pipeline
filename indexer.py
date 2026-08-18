"""
indexer.py
Índice de busca sobre os chunks. Usa TF-IDF (scikit-learn) como
baseline leve e sem dependências externas de API -- em produção,
essa classe seria trocada por embeddings + um banco vetorial
(ex: pgvector, Qdrant, FAISS), mantendo a mesma interface.
"""
from __future__ import annotations
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from chunker import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float


class LegalIndex:
    """Índice de busca simples sobre uma coleção de chunks."""

    def __init__(self):
        self._chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None

    def add_documents(self, chunks: list[Chunk]) -> None:
        self._chunks.extend(chunks)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        if not self._chunks:
            return
        texts = [c.text for c in self._chunks]
        self._vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents="unicode",
            ngram_range=(1, 2),
        )
        self._matrix = self._vectorizer.fit_transform(texts)

    def search(self, query: str, k: int = 3) -> list[SearchResult]:
        if not self._chunks or self._vectorizer is None:
            return []
        query_vec = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self._matrix).flatten()
        ranked = sorted(zip(self._chunks, scores), key=lambda x: x[1], reverse=True)
        return [SearchResult(chunk=c, score=float(s)) for c, s in ranked[:k] if s > 0]

    def __len__(self) -> int:
        return len(self._chunks)
