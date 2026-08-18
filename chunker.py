"""
chunker.py
Divide documentos longos em pedaços (chunks) menores, com overlap,
prontos para indexação e para caber no contexto de um prompt de LLM.

Estratégia: tenta quebrar por artigo (padrão de textos normativos
brasileiros: "Art. 1º", "Art. 2º", ...) e, se não encontrar artigos,
cai para quebra por tamanho fixo com overlap.
"""
from __future__ import annotations
import re
from dataclasses import dataclass

ARTICLE_PATTERN = re.compile(r"(?=Art\.\s*\d+º?[\.\s])")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    index: int


def chunk_by_article(doc_id: str, text: str) -> list[Chunk]:
    """Quebra o texto em um chunk por artigo, quando o padrão existe."""
    parts = [p.strip() for p in ARTICLE_PATTERN.split(text) if p.strip()]
    if len(parts) <= 1:
        return []
    return [
        Chunk(chunk_id=f"{doc_id}::art{i}", doc_id=doc_id, text=part, index=i)
        for i, part in enumerate(parts)
    ]


def chunk_fixed_size(doc_id: str, text: str, size: int = 500, overlap: int = 80) -> list[Chunk]:
    """Fallback: quebra por tamanho fixo de caracteres com overlap."""
    chunks = []
    start = 0
    idx = 0
    while start < len(text):
        end = start + size
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(chunk_id=f"{doc_id}::chunk{idx}", doc_id=doc_id, text=piece, index=idx))
            idx += 1
        start += size - overlap
    return chunks


def chunk_document(doc_id: str, text: str, size: int = 500, overlap: int = 80) -> list[Chunk]:
    """Escolhe automaticamente a melhor estratégia de chunking para o texto."""
    by_article = chunk_by_article(doc_id, text)
    if by_article:
        return by_article
    return chunk_fixed_size(doc_id, text, size=size, overlap=overlap)
