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

# ── ПРОФИЛЬ конфигов: configs/<PROFILE>/ → выход в data/output/<PROFILE>/ ──
# Для другой задачи: скопируй configs/default в configs/<имя>, поменяй промпты, укажи имя здесь.
PROFILE = "default"
model_cfg, prompt_cfg, judge_cfg = lp.load_profile(PROFILE)

print("профиль  :", PROFILE, "→ выход:", model_cfg.output.dir)
print("provider :", model_cfg.provider, "| model:", model_cfg.model)
print("base_url :", model_cfg.base_url)
print("workers  :", model_cfg.workers, "| retries:", model_cfg.max_retries,
      "| structured:", model_cfg.structured_output)
"""),

    md("""## §1. Конфиг модели + входные данные
Какие колонки уходят в LLM (`input_fields`), ключ для джойна (`id_field`), эталон для метрик (`ground_truth`).
**Режим прогона** берётся из `model.yaml`: `chunk_size` (0 = весь файл, >0 = потоковые чанки) и
`pack_size` (0/1 = по одной строке, >1 = батчи по N строк в запросе)."""),
    code("""
ic = model_cfg.input
print("файл        :", ic.file)
print("id_field    :", ic.id_field)
print("input_fields:", ic.input_fields)
print("ground_truth:", ic.ground_truth)
print("limit       :", ic.limit or "все строки")
print("режим       :", "чанк-стриминг" if model_cfg.chunked else "весь файл",
      "| chunk_size:", model_cfg.chunk_size, "| pack_size:", model_cfg.effective_pack_size)

# превью — только первые строки (в чанк-режиме весь файл в память не грузим)
preview_df = io_utils.preview_input(model_cfg, n=5)
print(f"\\nпревью входа ({len(preview_df)} стр.):")
preview_df.head(3)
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
# Пример промпта для первой строки (с few-shot примерами, если заданы)
print("few-shot примеров:", len(prompt_cfg.examples), "| n_samples:", model_cfg.n_samples)
row0 = preview_df.iloc[0].to_dict()
msgs = lp.build_messages(prompt_cfg.header, prompt_cfg.llm_columns, row0,
                         model_cfg.input.input_fields, examples=prompt_cfg.examples,
                         json_object_mode=model_cfg.structured_output == "json_object")
print("SYSTEM:\\n", msgs[0]["content"][:700], "\\n", "-" * 60)
print("USER:\\n", msgs[1]["content"][:1500])
"""),

    md("""## §3. Запуск
`lp.run_pipeline` сам выбирает режим по конфигу: **весь файл** (chunk_size=0) или **потоковые чанки**
(chunk_size>0, resume + CSV), а `pack_size>1` включает **батчи** (N строк в одном запросе) внутри любого
режима. Параллельно (`workers`), ретраи с backoff, проверка по схеме, checkpoint (можно прервать/возобновить)."""),
    code("""
# Режим (чанки/весь файл, батчи) полностью из model.yaml — ничего менять в коде не нужно.
result = lp.run_pipeline(model_cfg, prompt_cfg)

if result["mode"] == "chunk":
    input_df = results_df = merged = None
    print("\\nчанк-режим — результат в CSV:", result["output"])
    print("судья/метрики (§5–§6) в чанк-режиме считай на выборке: scripts/sample_quality.py")
else:
    input_df, results_df, merged = result["input_df"], result["results_df"], result["df"]
    print("готово строк:", len(results_df), "| ошибок:", int((results_df['_status'] != 'ok').sum()))
    display(results_df.head())
"""),

    md("## §4. Сохранение\nИсходник + результаты по ключу `_id`. `run_pipeline` уже сохранил файл в §3 — здесь просто показываем."),
    code("""
print("сохранено:", result["output"])
if merged is not None:
    display(merged.head(3))
else:
    print("чанк-режим: файл дописывается потоково по мере обработки чанков.")
"""),

    md("""## §5. Судья (LLM-as-judge)
Независимая модель перепроверяет результат: балл 1-5 по каждому критерию + общий вердикт.
Критерии — в `configs/judge.yaml`."""),
    code("""
if results_df is None:
    judge_df = None
    print("чанк-режим: судью запускай на выборке — scripts/sample_quality.py")
else:
    judge = lp.Judge(judge_cfg, model_cfg, prompt_cfg)
    judge_df = judge.run(input_df, results_df)
    print("оценено судьёй:", len(judge_df))
    display(judge_df.head(3))
"""),

    md("""## §6. Оценка метрик
Сравнение с эталоном (`ground_truth`) по типу поля: accuracy/F1 и confusion для категорий, MAE/корреляция
для чисел, fuzzy для текста. Плюс агрегаты судьи и сводка по токенам/стоимости.

**Метрики по эталону не зависят от судьи** — эту секцию можно запустить сразу после §4, до §5.
Запустишь судью (§5) позже — просто перезапусти §6, добавятся его агрегаты."""),
    code("""
# метрики по эталону НЕ зависят от судьи — если §5 ещё не выполнялась, судья не учитывается
if results_df is None:
    print("чанк-режим: метрики считай на выборке — scripts/sample_quality.py")
else:
    judge_df = judge_df if "judge_df" in globals() else None
    merged = io_utils.build_merged(input_df, results_df, judge_df)
    io_utils.save_results(merged, model_cfg.output)

    mt = metrics.evaluate(merged, prompt_cfg, model_cfg)
    print("МЕТРИКИ ПО ЭТАЛОНУ (n = по скольким строкам, of = всего):")
    display(mt)
    for _, r in mt.iterrows():
        print(f"  {r['field']}: посчитано по {r['n']} из {r['of']} строк ({r['of'] - r['n']} без эталона)")
"""),
    code("""
# Confusion matrix для категориальных полей с эталоном
if merged is not None:
    cat_cols = [c for c in prompt_cfg.columns
                if c.name in model_cfg.input.ground_truth and c.type in ("category", "bool")]
    for c in cat_cols:
        metrics.plot_confusion(merged, c.name, model_cfg.input.ground_truth[c.name])
        plt.tight_layout(); plt.show()
"""),
    code("""
if merged is not None:
    print("РАСХОДЫ И ПРОГОН:")
    display(pd.Series(metrics.cost_summary(merged)))

    print("\\nСУДЬЯ:")
    js = metrics.judge_summary(judge_df)
    display(pd.Series(js, dtype=object) if js else "судья не запускался (§5) — метрики выше от него не зависят")
    if judge_df is not None and len(judge_df):
        metrics.plot_score_hist(judge_df); plt.tight_layout(); plt.show()
else:
    print("чанк-режим: расходы — в сводке §3; судья/метрики — на выборке (sample_quality.py)")
"""),
    code("""
# Строки с самой низкой уверенностью (self-consistency, n_samples>1) — кандидаты на ручную проверку
if merged is not None and model_cfg.n_samples > 1 and "_confidence" in merged.columns:
    low = merged.sort_values("_confidence").head(10)
    cols = ["_id", "_confidence"] + [c.name for c in prompt_cfg.columns if c.source == "llm"]
    display(low[[c for c in cols if c in low.columns]])
else:
    print("self-consistency выключен (n_samples=1) или чанк-режим — confidence неинформативен")
"""),

    md("""## §7. Журнал прогонов и сравнение
Сохраняем прогон (снимок конфига + метрики) в `runs/` и сравниваем версии между собой —
видно, как правки промпта / модель / n_samples влияют на качество и стоимость."""),
    code("""
from llm_pipeline import tracking
if merged is not None:
    run_id, rec = tracking.log_run(model_cfg, prompt_cfg, judge_cfg, merged, judge_df,
                                   notes=f"профиль {PROFILE}")
    print("записан прогон:", run_id, "| профиль:", PROFILE)
else:
    print("чанк-режим: залогируй прогон после оценки на выборке (sample_quality.py)")

# сравнение всех прогонов (одна строка = один прогон)
tracking.compare_runs()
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
