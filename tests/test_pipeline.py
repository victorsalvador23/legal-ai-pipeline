"""
Testes automatizados do pipeline. Cobrem cada etapa: ingestão,
chunking, indexação/busca, extração e avaliação.

Rodar com: pytest -v
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from ingest import load_document, load_directory
from chunker import chunk_document, chunk_by_article, chunk_fixed_size
from indexer import LegalIndex
from extractor import extract_metadata_regex, build_extraction_prompt, extract_metadata_llm
from evaluate import evaluate

SAMPLE_DIR = Path(__file__).parent.parent / "sample_data"


def test_load_document_reads_text():
    doc = load_document(str(SAMPLE_DIR / "lei_exemplo_1.txt"))
    assert doc.doc_id == "lei_exemplo_1"
    assert "Governo Digital" in doc.text


def test_load_directory_finds_all_files():
    docs = load_directory(str(SAMPLE_DIR), pattern="*.txt")
    assert len(docs) == 2


def test_chunk_by_article_splits_on_articles():
    text = "Preâmbulo.\nArt. 1º Primeiro artigo.\nArt. 2º Segundo artigo."
    chunks = chunk_by_article("doc1", text)
    # o texto antes do primeiro "Art." vira seu próprio chunk (preâmbulo)
    assert len(chunks) == 3
    assert chunks[0].text.startswith("Preâmbulo")
    assert chunks[1].text.startswith("Art. 1º")
    assert chunks[2].text.startswith("Art. 2º")


def test_chunk_fixed_size_respects_overlap():
    text = "a" * 1000
    chunks = chunk_fixed_size("doc1", text, size=200, overlap=50)
    assert len(chunks) > 1
    # o fim do primeiro chunk deve reaparecer no início do segundo (overlap)
    assert chunks[0].text[-10:] in chunks[1].text


def test_chunk_document_prefers_article_split():
    doc = load_document(str(SAMPLE_DIR / "lei_exemplo_1.txt"))
    chunks = chunk_document(doc.doc_id, doc.text)
    assert len(chunks) >= 3  # a lei de exemplo tem 3 artigos (+ preâmbulo)
    # ao menos os chunks a partir do 2º devem começar em um "Art."
    assert all("Art." in c.text for c in chunks[1:])


def test_index_search_returns_relevant_chunk():
    docs = load_directory(str(SAMPLE_DIR), pattern="*.txt")
    index = LegalIndex()
    for doc in docs:
        index.add_documents(chunk_document(doc.doc_id, doc.text))

    results = index.search("princípios do Governo Digital", k=2)
    assert len(results) > 0
    # o resultado top-1 deve vir do artigo que menciona princípios
    assert "princípio" in results[0].chunk.text.lower()


def test_index_empty_search_returns_empty():
    index = LegalIndex()
    assert index.search("qualquer coisa") == []


def test_extract_metadata_regex_lei():
    doc = load_document(str(SAMPLE_DIR / "lei_exemplo_1.txt"))
    meta = extract_metadata_regex(doc.doc_id, doc.text)
    assert meta.tipo_norma == "LEI"
    assert meta.numero == "14.129"
    assert meta.data == "2021-03-29"


def test_extract_metadata_regex_decreto():
    doc = load_document(str(SAMPLE_DIR / "decreto_exemplo_2.txt"))
    meta = extract_metadata_regex(doc.doc_id, doc.text)
    assert meta.tipo_norma == "DECRETO"
    assert meta.numero == "10.332"
    assert meta.data == "2020-04-28"


def test_build_extraction_prompt_contains_schema():
    prompt = build_extraction_prompt("Art. 1º Texto de teste.")
    assert "tipo_norma" in prompt
    assert "JSON" in prompt


def test_extract_metadata_llm_falls_back_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    doc = load_document(str(SAMPLE_DIR / "lei_exemplo_1.txt"))
    result = extract_metadata_llm(doc.doc_id, doc.text)
    assert result["_source"].startswith("regex_fallback")
    assert result["numero"] == "14.129"


def test_evaluate_computes_accuracy():
    predictions = [
        {"tipo_norma": "LEI", "numero": "14.129", "data": "2021-03-29"},
        {"tipo_norma": "DECRETO", "numero": "9999", "data": "2020-04-28"},  # numero errado
    ]
    gold = [
        {"tipo_norma": "LEI", "numero": "14.129", "data": "2021-03-29"},
        {"tipo_norma": "DECRETO", "numero": "10.332", "data": "2020-04-28"},
    ]
    report = evaluate(predictions, gold)
    assert report.overall_accuracy == 5 / 6  # 5 de 6 campos corretos
    numero_field = next(f for f in report.field_reports if f.field == "numero")
    assert numero_field.correct == 1
    assert numero_field.total == 2
