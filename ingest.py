"""
ingest.py
Camada de ingestão de documentos.

Suporta .txt/.md nativamente. Para PDFs reais, tenta usar pypdf se
estiver instalado -- em produção, essa é a camada onde entrariam
scrapers de Diário Oficial, uploads de usuários, etc.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path


@dataclass
class RawDocument:
    doc_id: str
    source_path: str
    text: str


def load_document(path: str) -> RawDocument:
    """Carrega um documento a partir de um caminho no disco."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Documento não encontrado: {path}")

    suffix = p.suffix.lower()
    if suffix in (".txt", ".md"):
        text = p.read_text(encoding="utf-8")
    elif suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ImportError(
                "Para ler PDFs instale: pip install pypdf --break-system-packages"
            ) from exc
        reader = PdfReader(str(p))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        raise ValueError(f"Formato não suportado: {suffix}")

    return RawDocument(doc_id=p.stem, source_path=str(p), text=text)


def load_directory(dir_path: str, pattern: str = "*.txt") -> list[RawDocument]:
    """Carrega todos os documentos de um diretório que casam com o padrão."""
    p = Path(dir_path)
    return [load_document(str(f)) for f in sorted(p.glob(pattern))]
