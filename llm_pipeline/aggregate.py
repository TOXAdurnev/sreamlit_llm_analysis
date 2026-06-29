"""Self-consistency: агрегация нескольких сэмплов одной строки + оценка уверенности.

categorical/bool — голосование большинством; number — медиана; text — самый частый дословно.
confidence по полю = доля сэмплов, согласных с выбранным значением (для number — в пределах ±0.5).
"""
from __future__ import annotations

import statistics
from collections import Counter

from .config import ColumnSpec


def aggregate_samples(llm_columns: list[ColumnSpec], samples: list[dict]) -> tuple[dict, dict]:
    """Возвращает (agg_values, confidences) по LLM-полям."""
    agg: dict = {}
    conf: dict = {}
    n = len(samples)
    for col in llm_columns:
        vals = [s[col.name] for s in samples if s and s.get(col.name) is not None]
        if not vals:
            agg[col.name] = None
            conf[col.name] = 0.0
            continue

        if col.type == "number":
            med = statistics.median(vals)
            # целочисленные поля округляем
            if col.is_integer:
                med = int(round(med))
            agg[col.name] = med
            close = sum(1 for v in vals if abs(float(v) - float(med)) <= 0.5)
            conf[col.name] = round(close / n, 3)
        else:  # category | bool | text
            counter = Counter(vals)
            val, cnt = counter.most_common(1)[0]
            agg[col.name] = val
            conf[col.name] = round(cnt / n, 3)
    return agg, conf
