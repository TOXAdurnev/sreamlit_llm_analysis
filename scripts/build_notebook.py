"""Генерирует notebooks/analysis.ipynb (6 секций) без зависимости от nbformat."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path("notebooks/analysis.ipynb")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md("""
# Анализ данных с помощью LLM

Пайплайн: **конфиг → прогон (1 строка = 1 запрос) → сохранение → судья → метрики**.

**Перед запуском:**
1. Скопируй `.env.example` в `.env` и впиши `OPENAI_API_KEY` / `OPENAI_BASE_URL`.
2. Параметры модели/прогона — в `configs/model.yaml`; поля анализа — в `configs/prompt.yaml`; судья — в `configs/judge.yaml`.
3. Хочешь прогнать без API (проверить пайплайн) — поставь `provider: mock` в `configs/model.yaml`.
"""),

    md("## §0. Setup\nИмпорты, ключи из `.env`, загрузка конфигов."),
    code("""
import os, sys, json
from pathlib import Path

# перейти в корень проекта (где лежит configs/)
ROOT = Path.cwd()
if not (ROOT / "configs").exists() and (ROOT.parent / "configs").exists():
    ROOT = ROOT.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
import matplotlib.pyplot as plt
import llm_pipeline as lp
from llm_pipeline import metrics, io_utils

model_cfg, prompt_cfg, judge_cfg = lp.load_configs("configs")
print("provider :", model_cfg.provider, "| model:", model_cfg.model)
print("base_url :", model_cfg.base_url)
print("workers  :", model_cfg.workers, "| retries:", model_cfg.max_retries,
      "| structured:", model_cfg.structured_output)
"""),

    md("""## §1. Конфиг модели + входные данные
Какие колонки уходят в LLM (`input_fields`), ключ для джойна (`id_field`), эталон для метрик (`ground_truth`)."""),
    code("""
ic = model_cfg.input
print("файл        :", ic.file)
print("id_field    :", ic.id_field)
print("input_fields:", ic.input_fields)
print("ground_truth:", ic.ground_truth)
print("limit       :", ic.limit or "все строки")

input_df = io_utils.read_input(model_cfg)
print(f"\\nзагружено строк: {len(input_df)}")
input_df.head(3)
"""),

    md("""## §2. Конфиг промпта + схема выходных полей
Шапка + столбцы (`name/type/prompt`) автоматически собираются в JSON-схему. Ниже — таблица полей,
итоговая схема (уходит на API) и пример промпта для первой строки."""),
    code("""
cols_view = pd.DataFrame([{
    "name": c.name, "type": c.type, "source": c.source,
    "options/range": c.options or c.range or "", "prompt": c.prompt,
} for c in prompt_cfg.columns])
display(cols_view)

schema = lp.build_json_schema(prompt_cfg.columns, wire=True)
print("JSON-схема на API:")
print(json.dumps(schema, ensure_ascii=False, indent=2))
"""),
    code("""
# Пример промпта для первой строки
row0 = input_df.iloc[0].to_dict()
msgs = lp.build_messages(prompt_cfg.header, prompt_cfg.llm_columns, row0,
                         model_cfg.input.input_fields,
                         json_object_mode=model_cfg.structured_output == "json_object")
print("SYSTEM:\\n", msgs[0]["content"][:900], "\\n", "-" * 60)
print("USER:\\n", msgs[1]["content"])
"""),

    md("""## §3. Запуск
1 строка = 1 запрос, параллельно (`workers`). Ретраи с backoff, проверка валидности по схеме,
checkpoint в `data/output/checkpoint.jsonl` (можно прервать и возобновить)."""),
    code("""
runner = lp.PipelineRunner(model_cfg, prompt_cfg)
results_df = runner.run(input_df)
print("готово строк:", len(results_df), "| ошибок:", int((results_df['_status'] != 'ok').sum()))
results_df.head()
"""),

    md("## §4. Сохранение\nИсходник + результаты по ключу `_id` → `data/output/results.xlsx`."),
    code("""
merged = io_utils.build_merged(input_df, results_df)
path = io_utils.save_results(merged, model_cfg.output)
print("сохранено:", path)
merged.head(3)
"""),

    md("""## §5. Судья (LLM-as-judge)
Независимая модель перепроверяет результат: балл 1-5 по каждому критерию + общий вердикт.
Критерии — в `configs/judge.yaml`."""),
    code("""
judge = lp.Judge(judge_cfg, model_cfg, prompt_cfg)
judge_df = judge.run(input_df, results_df)
print("оценено судьёй:", len(judge_df))
judge_df.head(3)
"""),

    md("""## §6. Оценка метрик
Сравнение с эталоном (`ground_truth`) по типу поля: accuracy/F1 и confusion для категорий, MAE/корреляция
для чисел, fuzzy для текста. Плюс агрегаты судьи и сводка по токенам/стоимости."""),
    code("""
# финальный merged уже с судьёй — пересохраняем
merged = io_utils.build_merged(input_df, results_df, judge_df)
io_utils.save_results(merged, model_cfg.output)

print("МЕТРИКИ ПО ЭТАЛОНУ:")
display(metrics.evaluate(merged, prompt_cfg, model_cfg))
"""),
    code("""
# Confusion matrix для категориальных полей с эталоном
cat_cols = [c for c in prompt_cfg.columns
            if c.name in model_cfg.input.ground_truth and c.type in ("category", "bool")]
for c in cat_cols:
    metrics.plot_confusion(merged, c.name, model_cfg.input.ground_truth[c.name])
    plt.tight_layout(); plt.show()
"""),
    code("""
print("РАСХОДЫ И ПРОГОН:")
display(pd.Series(metrics.cost_summary(merged)))

print("\\nСУДЬЯ:")
js = metrics.judge_summary(judge_df)
display(pd.Series(js, dtype=object) if js else "нет данных судьи")
if len(judge_df):
    metrics.plot_score_hist(judge_df); plt.tight_layout(); plt.show()
"""),
]


def main():
    for i, c in enumerate(CELLS):
        c["id"] = f"cell{i:02d}"  # nbformat 4.5+: у каждой ячейки должен быть id
    nb = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python (analysis_llm)",
                           "language": "python", "name": "analysis-llm"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("OK ->", OUT)


if __name__ == "__main__":
    main()
