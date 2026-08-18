# Legal AI Pipeline — projeto de exemplo

Pipeline pequeno que ingere textos normativos (leis, decretos), indexa
para busca, extrai metadados estruturados (via regex e via prompt
pronto para LLM) e avalia a qualidade da extração com métricas.

Feito para praticar exatamente o que a vaga de Estágio Dev na **JX
Tecnologia e IA** descreve.

## Como cada parte mapeia para os requisitos da vaga

| Requisito da vaga | Onde está no projeto |
|---|---|
| Ingestão de documentos | `ingest.py` |
| Indexação de documentos | `indexer.py` (TF-IDF; trocável por embeddings + banco vetorial) |
| Escrever e iterar prompts para extração estruturada | `extractor.py` → `build_extraction_prompt` |
| Avaliação de documentos / métricas de qualidade | `evaluate.py` |
| Testes | `tests/test_pipeline.py` (12 testes, pytest) |
| Python | todo o projeto |
| Noções de banco vetorial / indexação semântica | `indexer.py` documenta o caminho de evolução TF-IDF → embeddings |

## Rodando

```bash
pip install -r requirements.txt
python main.py          # demo fim-a-fim
pytest -v                # roda os 12 testes
```

## Estrutura

```
legal_ai_pipeline/
├── ingest.py        # carrega .txt/.pdf do disco
├── chunker.py        # quebra por artigo (ou tamanho fixo, fallback)
├── indexer.py         # busca via TF-IDF (baseline leve p/ banco vetorial)
├── extractor.py       # extração via regex + prompt pronto p/ LLM
├── evaluate.py         # precisão por campo vs. gold set
├── main.py             # demo fim-a-fim
├── sample_data/        # 2 textos normativos fictícios (Lei + Decreto)
└── tests/test_pipeline.py
```

## Decisões de design (e por quê)

- **TF-IDF em vez de embeddings**: sem depender de API paga, o índice
  já fica funcional e testável. A interface de `LegalIndex` foi
  desenhada para trocar o motor por embeddings (ex: `sentence-transformers`
  ou API da Anthropic/OpenAI) sem mudar quem consome o índice.
- **Regex como baseline de extração**: em textos regulares (Diário
  Oficial segue um padrão bem fixo de cabeçalho), regex já resolve boa
  parte do problema com custo zero de API — e serve como *sanity
  check* barato para comparar com a extração via LLM.
- **Prompt de extração isolado em uma função** (`build_extraction_prompt`):
  facilita iterar o prompt (mudar o schema, adicionar exemplos
  few-shot, testar variações) sem tocar no resto do pipeline — é
  basicamente um "prompt versionado".
- **`extract_metadata_llm` cai para regex se não houver API key**: o
  pipeline roda fim-a-fim mesmo sem credenciais, o que facilita revisão
  e CI.

## Próximos passos (se fosse virar um projeto real)

- Trocar TF-IDF por embeddings + banco vetorial (pgvector/Qdrant).
- Few-shot no prompt de extração com exemplos de casos difíceis
  (textos com OCR ruim, formatos irregulares).
- Métricas por tipo de norma (leis vs. portarias podem ter taxas de
  acerto bem diferentes).
- Ligar `extract_metadata_llm` de fato à API da Anthropic e comparar
  precisão contra o baseline de regex num gold set maior.
