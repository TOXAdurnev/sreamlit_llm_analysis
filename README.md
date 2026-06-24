# Анализ данных с помощью LLM

Конфиг-driven пайплайн: берёт таблицу (xlsx/csv), прогоняет каждую строку через LLM
по описанным в YAML полям, проверяет результат судьёй и считает метрики.

**Поток:** `конфиг → прогон (1 строка = 1 запрос) → сохранение → судья → метрики`

## Структура

```
configs/        model.yaml (модель+вход), prompt.yaml (поля), judge.yaml (судья)
llm_pipeline/   движок: config, schema_builder, prompt_builder, client, runner, judge, metrics, io_utils
data/input/     входные файлы (демо: calls.csv)
data/output/    результаты + checkpoint.jsonl
scripts/        generate_demo_data.py, build_notebook.py, smoke_test.py
notebooks/      analysis.ipynb  ← основная тетрадка (6 секций)
```

## Быстрый старт

```powershell
# 1. Окружение
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Ключи
copy .env.example .env        # впиши OPENAI_API_KEY и OPENAI_BASE_URL

# 3. Демо-данные (если нет своих)
.venv\Scripts\python.exe scripts\generate_demo_data.py

# 4. Тетрадка
jupyter lab notebooks\analysis.ipynb   # выбери kernel "Python (analysis_llm)"
```

Проверить пайплайн **без API** (mock-режим):

```powershell
.venv\Scripts\python.exe scripts\smoke_test.py
```

## Конфиги

### `configs/model.yaml` — модель и вход
- `provider`: `openai` (любой OpenAI-совместимый эндпоинт) или `mock` (без сети).
- `model`, `temperature`, `max_tokens`.
- `workers` — параллельных запросов; `max_retries`, `timeout`, `backoff_base`, `rate_limit_rpm`.
- `structured_output`: `json_schema` (строго) или `json_object` (фолбэк для прокси без strict).
- `input.file / sheet / id_field / input_fields / limit`.
  - `id_field` — ключ для джойна: имя колонки, список (составной) или `auto`.
  - `input_fields` — какие колонки уходят в LLM.
  - `ground_truth` — маппинг «выходное поле → колонка эталона» для метрик.
- `pricing.input_per_1k / output_per_1k` — для расчёта стоимости (0 = только токены).

### `configs/prompt.yaml` — что считать
`header` — шапка с плейсхолдером `{inputs}`. `columns` — выходные поля:

```yaml
- name: tonality
  type: category            # text | category | bool | number
  options: [поз, нейтр, нег] # для category
  range: [1, 10]            # для number
  inputs: [dialogue_text]   # необязательно: свои входы для поля
  source: llm               # llm (по умолчанию) | regex
  pattern: '=== Диалог \d+ ===' # для source: regex
  prompt: "Определи тональность."
```

### `configs/judge.yaml` — судья
`criteria` (балл 1-5 + комментарий) и `verdict_options` (категории общего вердикта).

## Подключить свои данные
1. Положи файл в `data/input/`, укажи путь в `model.yaml → input.file`.
2. Пропиши `id_field`, `input_fields`, при наличии эталона — `ground_truth`.
3. Опиши нужные поля в `prompt.yaml → columns`.
4. Запусти тетрадку.

> ⚠️ **Excel-ловушка:** если текст в ячейке начинается с `=` (например `=== Диалог 1 ===`),
> Excel считает её формулой и при чтении xlsx значение теряется (NaN). Для таких данных
> используй **CSV** (как в демо) или убедись, что ячейки не начинаются с `=`.
> `read_input` предупредит, если входная колонка оказалась пустой.

Прогон возобновляемый: результаты пишутся в `data/output/checkpoint.jsonl`,
при перезапуске уже посчитанные `id` пропускаются (`output.resume: true`).
