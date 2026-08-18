"""
evaluate.py
Métricas de qualidade para a extração estruturada.

Compara a saída do extrator contra um "gold set" anotado manualmente
(pequeno, mas representativo) e calcula precisão por campo -- a base
de qualquer processo de avaliação de extração de informação.
"""
from __future__ import annotations
from dataclasses import dataclass

FIELDS = ["tipo_norma", "numero", "data"]


@dataclass
class FieldReport:
    field: str
    correct: int
    total: int

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0


@dataclass
class EvalReport:
    field_reports: list[FieldReport]
    n_documents: int

    @property
    def overall_accuracy(self) -> float:
        total_correct = sum(f.correct for f in self.field_reports)
        total_fields = sum(f.total for f in self.field_reports)
        return total_correct / total_fields if total_fields else 0.0

    def summary(self) -> str:
        lines = [f"Avaliação sobre {self.n_documents} documento(s):"]
        for f in self.field_reports:
            lines.append(f"  {f.field:12s}: {f.correct}/{f.total} corretos ({f.accuracy:.0%})")
        lines.append(f"  {'GERAL':12s}: {self.overall_accuracy:.0%}")
        return "\n".join(lines)


def evaluate(predictions: list[dict], gold: list[dict]) -> EvalReport:
    """
    predictions e gold: listas de dicts na mesma ordem, cada um com
    (ao menos) as chaves em FIELDS.
    """
    assert len(predictions) == len(gold), "predictions e gold devem ter o mesmo tamanho"

    field_reports = []
    for field in FIELDS:
        correct = sum(
            1 for pred, g in zip(predictions, gold)
            if str(pred.get(field)).strip().lower() == str(g.get(field)).strip().lower()
        )
        field_reports.append(FieldReport(field=field, correct=correct, total=len(gold)))

    return EvalReport(field_reports=field_reports, n_documents=len(gold))
