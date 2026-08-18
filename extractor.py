"""
extractor.py
Extração estruturada de metadados de textos normativos.

Duas camadas, como um pipeline real de produção teria:

1. `extract_metadata_regex`: extrator determinístico via regex, usado
   como baseline e como "ground truth" barato para textos bem
   formatados (Diário Oficial segue um padrão bem regular).

2. `build_extraction_prompt` + `extract_metadata_llm`: prompt pronto
   para um LLM (ex: Claude), pedindo o mesmo schema em JSON. Essa é a
   camada que na vaga real seria iterada (prompt engineering) para
   lidar com textos irregulares, digitalizados via OCR, etc., onde
   regex sozinho quebra.
"""
from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, asdict

MESES = {
    "janeiro": 1, "fevereiro": 2, "março": 3, "abril": 4, "maio": 5, "junho": 6,
    "julho": 7, "agosto": 8, "setembro": 9, "outubro": 10, "novembro": 11, "dezembro": 12,
}

HEADER_PATTERN = re.compile(
    r"(?P<tipo>LEI|DECRETO|PORTARIA|RESOLUÇÃO|INSTRUÇÃO NORMATIVA)\s*"
    r"Nº\s*(?P<numero>[\d\.]+),?\s*DE\s*(?P<dia>\d{1,2})\s*DE\s*(?P<mes>[A-ZÇÃÕ]+)\s*DE\s*(?P<ano>\d{4})",
    re.IGNORECASE,
)


@dataclass
class ExtractedAct:
    tipo_norma: str | None
    numero: str | None
    data: str | None  # ISO YYYY-MM-DD quando possível
    ementa: str | None
    doc_id: str


def extract_metadata_regex(doc_id: str, text: str) -> ExtractedAct:
    """Extrai tipo, número e data da norma via regex do cabeçalho padrão."""
    match = HEADER_PATTERN.search(text)
    tipo = numero = data_iso = None
    if match:
        tipo = match.group("tipo").upper()
        numero = match.group("numero")
        mes_nome = match.group("mes").lower()
        mes_num = MESES.get(mes_nome)
        if mes_num:
            data_iso = f"{match.group('ano')}-{mes_num:02d}-{int(match.group('dia')):02d}"

    # Ementa: heurística -- primeiro parágrafo não vazio após o cabeçalho
    ementa = None
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if match:
        after_header = text[match.end():]
        for line in after_header.splitlines():
            line = line.strip()
            if line and not line.isupper():
                ementa = line
                break

    return ExtractedAct(tipo_norma=tipo, numero=numero, data=data_iso, ementa=ementa, doc_id=doc_id)


def build_extraction_prompt(text: str) -> str:
    """
    Monta o prompt que seria enviado a um LLM para extração estruturada.
    Esse é o tipo de prompt que se itera na vaga: schema explícito,
    instrução de responder só JSON, exemplo de formato de saída.
    """
    return f"""Você é um assistente especializado em textos normativos brasileiros.
Extraia do texto abaixo os seguintes campos e responda APENAS com um JSON válido,
sem nenhum texto antes ou depois:

{{
  "tipo_norma": string ou null,   // ex: "LEI", "DECRETO", "PORTARIA"
  "numero": string ou null,       // ex: "14.129"
  "data": string ou null,         // formato YYYY-MM-DD
  "ementa": string ou null,       // resumo oficial da norma, uma frase
  "artigos_principais": [string]  // lista curta dos artigos mais relevantes, resumidos
}}

Texto:
\"\"\"
{text[:3000]}
\"\"\"
"""


def extract_metadata_llm(doc_id: str, text: str) -> dict:
    """
    Chama um LLM (Claude) para extração estruturada, usando o prompt
    de build_extraction_prompt. Requer ANTHROPIC_API_KEY no ambiente.
    Se a chave não estiver disponível, cai para o extrator via regex
    (assim o pipeline continua rodando fim-a-fim sem API configurada).
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        fallback = extract_metadata_regex(doc_id, text)
        result = asdict(fallback)
        result["_source"] = "regex_fallback (defina ANTHROPIC_API_KEY para usar o LLM)"
        return result

    import anthropic  # import tardio: só é necessário nesse caminho

    client = anthropic.Anthropic(api_key=api_key)
    prompt = build_extraction_prompt(text)
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    raw = response.content[0].text
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"error": "resposta do LLM não era JSON válido", "raw": raw}
    parsed["doc_id"] = doc_id
    parsed["_source"] = "llm"
    return parsed
