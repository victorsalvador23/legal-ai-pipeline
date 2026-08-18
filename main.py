"""
main.py
Demonstração fim-a-fim do pipeline: ingestão -> chunking -> indexação
-> extração estruturada -> avaliação.

Rodar com: python main.py
"""
from dataclasses import asdict

from ingest import load_directory
from chunker import chunk_document
from indexer import LegalIndex
from extractor import extract_metadata_regex, extract_metadata_llm
from evaluate import evaluate

SAMPLE_DIR = "sample_data"

# Gold set anotado manualmente para os 2 documentos de exemplo
# (ordem alfabética por doc_id, igual à que load_directory retorna:
#  decreto_exemplo_2, lei_exemplo_1)
GOLD = [
    {"tipo_norma": "DECRETO", "numero": "10.332", "data": "2020-04-28"},
    {"tipo_norma": "LEI", "numero": "14.129", "data": "2021-03-29"},
]


def main():
    print("=== 1. Ingestão ===")
    docs = load_directory(SAMPLE_DIR, pattern="*.txt")
    print(f"{len(docs)} documento(s) carregado(s): {[d.doc_id for d in docs]}\n")

    print("=== 2. Chunking + Indexação ===")
    index = LegalIndex()
    for doc in docs:
        chunks = chunk_document(doc.doc_id, doc.text)
        index.add_documents(chunks)
        print(f"  {doc.doc_id}: {len(chunks)} chunks")
    print()

    print("=== 3. Busca (exemplo) ===")
    query = "princípios do Governo Digital"
    results = index.search(query, k=2)
    print(f"Query: '{query}'")
    for r in results:
        preview = r.chunk.text[:80].replace("\n", " ")
        print(f"  [score={r.score:.3f}] {r.chunk.chunk_id}: {preview}...")
    print()

    print("=== 4. Extração estruturada (regex, sem API configurada) ===")
    predictions = []
    for doc in docs:
        meta = extract_metadata_regex(doc.doc_id, doc.text)
        predictions.append(asdict(meta))
        print(f"  {doc.doc_id}: {meta}")
    print()

    print("=== 4b. Extração via LLM (usa ANTHROPIC_API_KEY se disponível) ===")
    llm_result = extract_metadata_llm(docs[0].doc_id, docs[0].text)
    print(f"  {docs[0].doc_id}: {llm_result}\n")

    print("=== 5. Avaliação de qualidade ===")
    report = evaluate(predictions, GOLD)
    print(report.summary())


if __name__ == "__main__":
    main()
