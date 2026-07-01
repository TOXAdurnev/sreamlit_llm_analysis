"""Сборка JSON Schema из столбцов и валидация ответов LLM (§2, §3).

Важно: на API уходит "wire"-схема без числовых границ (minimum/maximum),
т.к. не все OpenAI-совместимые эндпоинты в strict-режиме их поддерживают.
Границы и enum проверяем локально (validate_against_schema) — это и есть
проверка «валидности ответа», по которой запускается ретрай.
"""
from __future__ import annotations

from typing import Any

from .config import ColumnSpec


def field_schema(col: ColumnSpec, wire: bool = False) -> dict:
    desc = col.prompt or col.name
    if col.type == "text":
        return {"type": "string", "description": desc}
    if col.type == "category":
        return {"type": "string", "enum": list(col.options or []), "description": desc}
    if col.type == "bool":
        return {"type": "boolean", "description": desc}
    if col.type == "number":
        s: dict[str, Any] = {"type": "integer" if col.is_integer else "number", "description": desc}
        if col.range and not wire:
            lo, hi = col.range
            s["minimum"] = int(lo) if col.is_integer else lo
            s["maximum"] = int(hi) if col.is_integer else hi
        return s
    raise ValueError(f"неизвестный тип столбца: {col.type}")


def build_json_schema(columns: list[ColumnSpec], name: str = "analysis", wire: bool = False) -> dict:
    """Схема только по LLM-столбцам (regex считается отдельно)."""
    props, required = {}, []
    for c in columns:
        if c.source != "llm":
            continue
        props[c.name] = field_schema(c, wire=wire)
        required.append(c.name)
    return {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }


def _coerce(spec: dict, value: Any):
    """Мягкое приведение типа (на случай json_object-фолбэка, где модель вернёт строку)."""
    t = spec.get("type")
    try:
        if t == "integer":
            return int(round(float(value)))
        if t == "number":
            return float(value)
        if t == "boolean":
            if isinstance(value, bool):
                return value
            return str(value).strip().lower() in {"true", "1", "да", "yes"}
        if t == "string":
            return str(value)
    except (ValueError, TypeError):
        return value
    return value


def validate_against_schema(schema: dict, data: dict) -> tuple[bool, list[str], dict]:
    """Проверяет data по полной схеме (с границами), мягко коэрсит типы.

    Возвращает (ok, errors, coerced).
    """
    errors: list[str] = []
    coerced: dict[str, Any] = {}
    props = schema.get("properties", {})

    for key in schema.get("required", []):
        if key not in data or data[key] is None:
            errors.append(f"нет поля '{key}'")

    for key, spec in props.items():
        if key not in data or data[key] is None:
            continue
        val = _coerce(spec, data[key])
        if "enum" in spec and val not in spec["enum"]:
            errors.append(f"'{key}'={val!r} не из {spec['enum']}")
        if spec.get("type") in {"integer", "number"} and isinstance(val, (int, float)):
            if "minimum" in spec and val < spec["minimum"]:
                errors.append(f"'{key}'={val} < min {spec['minimum']}")
            if "maximum" in spec and val > spec["maximum"]:
                errors.append(f"'{key}'={val} > max {spec['maximum']}")
        coerced[key] = val

    return (len(errors) == 0, errors, coerced)


# ---------- pack-режим: N строк в одном запросе ----------

def build_pack_schema(columns: list[ColumnSpec], name: str = "pack", wire: bool = False) -> dict:
    """Схема ответа на пакет: объект {items: [ {row_id, <поля>}, ... ]}."""
    item_props: dict[str, Any] = {"row_id": {"type": "integer", "description": "номер строки (1..N)"}}
    required = ["row_id"]
    for c in columns:
        if c.source != "llm":
            continue
        item_props[c.name] = field_schema(c, wire=wire)
        required.append(c.name)
    item = {"type": "object", "properties": item_props, "required": required,
            "additionalProperties": False}
    return {"type": "object", "properties": {"items": {"type": "array", "items": item}},
            "required": ["items"], "additionalProperties": False}


def validate_pack(pack_schema: dict, data: dict, expected_n: int) -> tuple[bool, list[str], dict]:
    """Проверяет пакетный ответ и раскладывает по row_id. Возвращает (ok, errors, {row_id: поля})."""
    items = data.get("items") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return False, ["нет массива items"], {}
    item_schema = pack_schema["properties"]["items"]["items"]
    mapping: dict[int, dict] = {}
    errors: list[str] = []
    for it in items:
        if not isinstance(it, dict):
            errors.append("item не объект")
            continue
        try:
            rid = int(it.get("row_id"))
        except (TypeError, ValueError):
            errors.append(f"плохой row_id: {it.get('row_id')!r}")
            continue
        ok, errs, coerced = validate_against_schema(item_schema, it)
        if not ok:
            errors.append(f"строка {rid}: {'; '.join(errs)}")
            continue
        coerced.pop("row_id", None)
        mapping[rid] = coerced
    missing = [i for i in range(1, expected_n + 1) if i not in mapping]
    if missing:
        errors.append(f"нет row_id: {missing}")
    ok = not errors and len(mapping) == expected_n
    return ok, errors, mapping
