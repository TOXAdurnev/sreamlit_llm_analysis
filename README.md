# Анализ данных с помощью LLM

Конфиг-driven пайплайн: берёт таблицу (xlsx/csv), прогоняет каждую строку через LLM
по описанным в YAML полям, проверяет результат LLM-судьёй и считает метрики.
Провайдер — любой OpenAI-совместимый (OpenAI, Azure, OpenRouter, прокси, локальные шлюзы).

**Поток:** `конфиг → прогон (1 строка = 1 запрос) → сохранение → судья → метрики → журнал`

## Возможности
- Структурированный вывод — строгая JSON-схема из YAML, с валидацией и ретраями.
- Параллельность, экспоненциальный backoff, rate-limit, **checkpoint / resume**.
- Типы полей `text | category | bool | number` + детерминированные `regex`-поля (без затрат токенов).
- Несколько входных колонок и свой набор входов на каждое поле.
- **Few-shot** примеры и **self-consistency** (голосование по N сэмплам + `_confidence`).
- **LLM-судья** с детерминированным вердиктом из баллов (без противоречий).
- Метрики по эталону, учёт токенов/стоимости, **журнал прогонов** для сравнения версий.
- `mock`-режим — прогнать весь пайплайн без API.

## Структура
```
configs/<профиль>/   model.yaml (модель+вход), prompt.yaml (поля+примеры), judge.yaml (судья)
  default/           базовый профиль (см. «Профили»)
llm_pipeline/        движок (разбор модулей ниже)
data/input/          входные файлы (демо: calls.csv)
data/output/<профиль>/  результаты + checkpoint.jsonl (по профилю)
runs/                журнал прогонов: снимки конфигов + метрики
scripts/             вспомогательные скрипты (см. «Скрипты»)
notebooks/           analysis.ipynb — основная тетрадка (§0 setup + §1–§7)
```

Модуль `llm_pipeline/`:
| файл | назначение |
|---|---|
| `config` | загрузка и валидация YAML-конфигов (pydantic) |
| `schema_builder` | YAML-поля → JSON-схема + валидация ответа |
| `prompt_builder` | сборка промптов из шапки/полей + few-shot |
| `client` | OpenAI-совместимый клиент + mock-режим |
| `runner` | параллель, ретраи, checkpoint, self-consistency |
| `aggregate` | голосование по сэмплам + confidence |
| `judge` | LLM-судья, вердикт из баллов |
| `metrics` | метрики по эталону, графики, стоимость |
| `io_utils` | чтение/запись xlsx·csv, merge, безопасная запись |
| `tracking` | журнал прогонов и сравнение версий |
| `stream` | потоковый чанк-режим для больших CSV (память + resume) |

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

Прогнать **без API** (mock): поставь `provider: mock` в `model.yaml` или задай env `LLM_PROVIDER=mock`.

## Скрипты
- `generate_demo_data.py` — синтетические звонки → `data/input/calls.csv`.
- `build_notebook.py` — пересобрать `notebooks/analysis.ipynb` из кода.
- `smoke_test.py` — быстрый прогон всего пайплайна в mock (без API), с проверками.
- `run_tests.py` — 3 интеграционных сценария (real, иначе mock): xlsx I/O, multi-input, edge-кейсы.
- `check_api.py` — диагностика подключения: один запрос с коротким таймаутом (ключ маскируется).
- `run_stream.py` — потоковый чанк-прогон большого CSV по профилю (resumable); `--estimate` для оценки.
- `sample_quality.py` — судья + метрики на случайной выборке из результата чанк-прогона.

## Профили
Конфиги живут в папках-профилях `configs/<профиль>/`. В §0 тетрадки выбираешь один:
```python
PROFILE = "default"
model_cfg, prompt_cfg, judge_cfg = lp.load_profile(PROFILE)
```
- Выход автоматически в `data/output/<профиль>/` — профили не затирают друг друга.
- Имя профиля идёт в журнал `runs/`; `compare_runs()` показывает колонку `profile` (сравнение версий промптов/моделей).

**Новый профиль** — полная копия: `cp -r configs/default configs/<имя>` (Windows: `xcopy /e /i configs\default configs\<имя>`),
поменяй промпты, укажи `PROFILE = "<имя>"`.

## Конфиги
Файлы профиля (пути ниже — относительно `configs/<профиль>/`):

### `model.yaml` — модель и вход
- `provider`: `openai` (любой OpenAI-совместимый эндпоинт) или `mock` (без сети).
- `model`, `temperature`, `max_tokens`.
- `n_samples` — >1 включает self-consistency (N сэмплов + голосование, колонка `_confidence`); `sample_temperature` — температура сэмплов.
- `workers` — параллельных запросов; `max_retries`, `timeout`, `backoff_base`, `rate_limit_rpm`, `preflight`.
- `structured_output`: `json_schema` (строго) или `json_object` (фолбэк для прокси без strict).
- `input.file / sheet / id_field / input_fields / limit`.
  - `id_field` — ключ для джойна: имя колонки, список (составной) или `auto`.
  - `input_fields` — какие колонки уходят в LLM.
  - `ground_truth` — маппинг «выходное поле → колонка эталона» для метрик.
- `pricing.input_per_1k / output_per_1k` — для расчёта стоимости (0 = только токены).

### `prompt.yaml` — что считать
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

`examples` (необязательно) — few-shot: список `inputs → outputs` (ожидаемый JSON LLM-полей), повышает точность.

### `judge.yaml` — судья
Судья перепроверяет результат и параллелится теми же `workers`, что и прогон.
`criteria` (балл 1-5 + комментарий) и `verdict_options` (шкала вердикта, лучшая→худшая).

- `verdict_mode`:
  - `from_scores` (по умолчанию) — вердикт детерминированно из баллов criteria: `verdict_agg`
    (`mean`|`min`) сворачивает баллы, `verdict_thresholds` (убыв.) задаёт пороги. Без противоречий,
    воспроизводимо. Холистику добавляй отдельным критерием (как `overall_trust`).
  - `model` — отдельное суждение модели (использует `verdict_prompt`); может расходиться с баллами.
- `comments: true|false` — писать ли текстовые обоснования. `false` = быстрый режим (только баллы),
  вердикт не меняется. Полезно: `true` для отладки/аудита, `false` для больших прогонов.

## Результат (`data/output/results.xlsx`)
Исходные колонки + поля LLM + `judge_*` (баллы, вердикт, комментарии) + мета:
`_status, _error, _retries, _samples, _confidence, _prompt_tokens, _completion_tokens, _total_tokens, _cost, _latency_s`
(+ `<поле>_conf` при self-consistency). Тот же набор пишется построчно в `data/output/checkpoint.jsonl`.

## Качество и трекинг
- **Few-shot** — `examples` в `prompt.yaml`. Дешёвый прирост точности.
- **Self-consistency** — `n_samples > 1`: N сэмплов + голосование (медиана для чисел) + колонка
  `_confidence` (и `<поле>_conf`) — флаг неуверенных строк для ручной проверки.
- **Журнал прогонов** — `tracking.log_run(...)` пишет снимок конфига + метрики в `runs/`,
  `tracking.compare_runs()` сводит прогоны в таблицу: сравнивай версии промптов/моделей по
  точности и стоимости (§7 тетрадки).

## Большие файлы (чанк-режим)
Для больших CSV (сотни тысяч — миллионы строк) обычный путь не годится (грузит всё в память,
xlsx не держит >1M строк). Включи потоковый режим в `model.yaml`:
```yaml
chunk_size: 5000                 # >0 = читать/обрабатывать порциями
output:
  results_file: results.csv      # ОБЯЗАТЕЛЬНО .csv (не xlsx)
```
Запуск (resumable — повторный запуск продолжает с места обрыва):
```powershell
.venv\Scripts\python.exe scripts\run_stream.py --profile segmentation --estimate   # оценка токенов/$
.venv\Scripts\python.exe scripts\run_stream.py --profile segmentation               # сам прогон
```
- **Память** ограничена одним чанком; результат **дописывается** в CSV по мере обработки.
- **Resume**: прогресс в `<results>.progress.json` + чекпойнт — при обрыве готовые чанки пропускаются,
  дублей нет.
- **Ключ**: для стабильного resume задай реальный `id_field` (не `auto`).
- **Судья/метрики** в этом режиме не считаются инлайн — прогони на выборке: `scripts\sample_quality.py`.
- **Реальность**: 1М синхронных запросов — десятки часов; поднимай `workers` в пределах лимитов API,
  гоняй в фоне (прогон возобновляемый). Перед боевым прогоном — `--estimate` и срез через `limit`.

**Ускорение — pack (N строк в одном запросе):** `pack_size: 5` в `model.yaml` передаёт 5 строк за
запрос → общий справочник/схема шлётся 1 раз на 5 строк (в ~5× меньше входных токенов и запросов —
особенно помогает при упоре в TPM/RPM). Ответ проверяется по `row_id`, при рассинхроне —
автоматический **фолбэк** на «1 строка = 1 запрос» (надёжность не теряется). Работает и в чанк-режиме,
и в обычном прогоне; держи при `n_samples: 1`, разумно 5–10.

## Подключить свои данные
1. Положи файл в `data/input/`, укажи путь в `model.yaml → input.file`.
2. Пропиши `id_field`, `input_fields`, при наличии эталона — `ground_truth`.
3. Опиши нужные поля в `prompt.yaml → columns`.
4. Запусти тетрадку.

> ⚠️ **Excel-ловушка:** если текст в ячейке начинается с `=` (например `=== Диалог 1 ===`),
> Excel считает её формулой и при чтении xlsx значение теряется (NaN). Для таких данных
> используй **CSV** (как в демо) или убедись, что ячейки не начинаются с `=`.
> `read_input` предупредит, если входная колонка оказалась пустой; запись xlsx защищена.

Прогон возобновляемый: результаты пишутся в `data/output/checkpoint.jsonl`,
при перезапуске уже посчитанные `id` пропускаются (`output.resume: true`).

## Диагностика
- **§3 «висит» / ошибки связи** — `python scripts\check_api.py` (нужен ответ `OK`). Перед прогоном
  движок и сам делает префлайт-проверку и падает понятной ошибкой, а не зависает.
- **Прокси не держит strict** — переключи `structured_output: json_object`.
- **Проверить пайплайн без API** — `python scripts\smoke_test.py` или `LLM_PROVIDER=mock`.
