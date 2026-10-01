"""Сборка сообщений для LLM из шапки, столбцов и данных строки (§2, §3)."""
from __future__ import annotations

import json

from .config import ColumnSpec


def render_inputs(row: dict, fields: list[str]) -> str:
    """Рендер входных полей строки в текст для подстановки в {inputs}."""
    lines = []
    for f in fields:
        val = row.get(f, "")
        if val is None or (isinstance(val, float) and val != val):  # None или NaN
            val = ""
        lines.append(f"- {f}:\n«{str(val).strip()}»")
    return "\n".join(lines)


def _hint(col: ColumnSpec) -> str:
    if col.type == "category" and col.options:
        if len(col.options) > 20:  # большой список — не дублируем в текст, его несёт схема
            return f" (одно значение из списка допустимых, {len(col.options)} вариантов)"
        return f" (одно из: {', '.join(col.options)})"
    if col.type == "bool":
        return " (true/false)"
    if col.type == "number" and col.range:
        return f" (число от {col.range[0]} до {col.range[1]})"
    return ""


def _examples_block(examples, used_fields) -> str:
    blocks = ["\nПримеры правильного разбора:"]
    for i, ex in enumerate(examples, 1):
        ex_in = render_inputs(ex.inputs, used_fields)
        ex_out = json.dumps(ex.outputs, ensure_ascii=False)
        blocks.append(f"--- Пример {i} ---\nВход:\n{ex_in}\nОтвет: {ex_out}")
    return "\n".join(blocks)


def build_messages(
    header: str,
    llm_columns: list[ColumnSpec],
    row: dict,
    global_inputs: list[str],
    examples=None,
    json_object_mode: bool = False,
) -> list[dict]:
    """Шапка + перечень полей (+ few-shot примеры) → messages для chat.completions."""
    # объединяем глобальные input_fields и per-column inputs
    used = list(global_inputs)
    for c in llm_columns:
        for f in (c.inputs or []):
            if f not in used:
                used.append(f)

    system = header.replace("{inputs}", render_inputs(row, used))

    parts = ["Заполни поля анализа:"]
    for i, c in enumerate(llm_columns, 1):
        based = f" [на основе: {', '.join(c.inputs)}]" if c.inputs else ""
        parts.append(f"{i}. {c.name}{_hint(c)}{based}: {c.prompt}")

    if examples:
        parts.append(_examples_block(examples, used))
        parts.append("\nТеперь разбери обращение из системного сообщения.")

    if json_object_mode:
        keys = ", ".join(c.name for c in llm_columns)
        parts.append(f"\nВерни СТРОГО валидный JSON-объект с ключами: {keys}. Без пояснений и текста вокруг.")

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(parts)},
    ]


def build_pack_messages(
    header: str,
    llm_columns: list[ColumnSpec],
    numbered_rows: list,          # [(row_id:int, row:dict), ...]
    global_inputs: list[str],
    json_object_mode: bool = False,
) -> list[dict]:
    """Один промпт на пакет из N строк: пронумерованные входы → массив объектов с row_id."""
    used = list(global_inputs)
    for c in llm_columns:
        for f in (c.inputs or []):
            if f not in used:
                used.append(f)

    blocks = [f"[Строка {rid}]\n{render_inputs(row, used)}" for rid, row in numbered_rows]
    system = header.replace("{inputs}", "\n\n".join(blocks))

    n = len(numbered_rows)
    parts = [f"Выше {n} строк (пронумерованы [Строка 1..{n}]). Обработай КАЖДУЮ независимо.",
             "Для каждой строки верни объект с полем row_id (её номер) и полями:"]
    for i, c in enumerate(llm_columns, 1):
        parts.append(f"{i}. {c.name}{_hint(c)}: {c.prompt}")
    parts.append(f"\nВерни РОВНО {n} объектов (по одному на строку), row_id от 1 до {n}, ничего не пропуская.")
    if json_object_mode:
        parts.append('Формат: {"items": [{"row_id": 1, ...}, ...]}')

    return [
        {"role": "system", "content": system},
        {"role": "user", "content": "\n".join(parts)},
    ]
