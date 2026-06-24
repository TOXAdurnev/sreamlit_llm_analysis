"""OpenAI-совместимый клиент + mock-режим (§3).

provider=openai → реальные запросы к chat.completions любого OpenAI-совместимого API.
provider=mock   → правдоподобные структурированные ответы без сети (для теста пайплайна).
"""
from __future__ import annotations

import json
import random


class ParseError(Exception):
    """Ответ модели не распарсился как JSON (повторяемая ошибка)."""


class LLMClient:
    def __init__(self, provider: str, api_key: str | None, base_url: str | None,
                 timeout: float, structured_output: str):
        self.provider = provider
        self.structured_output = structured_output
        self._client = None
        if provider == "openai":
            from openai import OpenAI
            self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    @property
    def json_object_mode(self) -> bool:
        return self.structured_output == "json_object"

    def complete(self, messages, schema, model, temperature, max_tokens):
        """Возвращает (data: dict, usage: dict, raw: str)."""
        if self.provider == "mock":
            return _mock_complete(schema)

        resp = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=self._response_format(schema),
        )
        raw = resp.choices[0].message.content or ""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ParseError(f"невалидный JSON: {e}") from e

        u = resp.usage
        usage = {
            "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(u, "completion_tokens", 0) or 0,
            "total_tokens": getattr(u, "total_tokens", 0) or 0,
        }
        return data, usage, raw

    def _response_format(self, schema):
        if self.structured_output == "json_schema":
            return {
                "type": "json_schema",
                "json_schema": {"name": "analysis", "schema": schema, "strict": True},
            }
        return {"type": "json_object"}


# ---------- mock ----------

_MOCK_TEXT = [
    "Клиент сообщил о проблеме, оператор помог её решить.",
    "Обсуждение статуса заказа и сроков доставки.",
    "Запрос на возврат средств, оформлен оператором.",
    "Вопрос по оплате, проведена сверка платежа.",
]


def _mock_value(spec: dict):
    t = spec.get("type")
    if "enum" in spec:
        return random.choice(spec["enum"])
    if t == "boolean":
        return random.choice([True, False])
    if t == "integer":
        lo = int(spec.get("minimum", 1))
        hi = int(spec.get("maximum", 10))
        return random.randint(lo, hi)
    if t == "number":
        lo = float(spec.get("minimum", 0.0))
        hi = float(spec.get("maximum", 1.0))
        return round(random.uniform(lo, hi), 2)
    return random.choice(_MOCK_TEXT)


def _mock_complete(schema):
    data = {k: _mock_value(v) for k, v in schema.get("properties", {}).items()}
    pt, ct = random.randint(200, 400), random.randint(40, 120)
    usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}
    return data, usage, json.dumps(data, ensure_ascii=False)
