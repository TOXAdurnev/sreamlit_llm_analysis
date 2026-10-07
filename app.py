"""Streamlit editor and runner for user-owned LLM table projects."""
from __future__ import annotations

import re
import copy
import hashlib
import json
import html
from datetime import datetime
from pathlib import Path

import streamlit as st
import pandas as pd

from analysis_jobs import (
    analysis_job_error, analysis_job_result, analysis_job_snapshot,
    forget_analysis_job, request_analysis_stop, start_analysis_job,
)
from llm_pipeline.config import JudgeConfig, ModelConfig, PromptConfig
from web_service import (
    UserProject, blank_project, bundle_filename, export_project, import_project,
    list_profiles, list_saved_projects, load_saved_project, preview_upload,
    run_project, save_project, sheet_names, template_project, validate_project,
    save_draft_state, load_draft_state, list_runs, load_run, input_overview,
    estimate_run, preview_prompt, result_frame, retry_failed_rows, PROJECTS_DIR,
    check_connection,
    connection_error_message,
    generate_task_from_sample, judge_sample, judge_histogram,
    calculate_metrics, METRIC_OPTIONS, save_assessment, load_assessment,
    JUDGE_PRESETS, generate_judge_from_sample, judge_result_sample, save_judge_combined,
    run_workspace, resumable_run, resumable_rows,
)


st.set_page_config(page_title="Конструктор анализа таблиц", page_icon="📊", layout="wide")


@st.cache_data(max_entries=8, show_spinner=False)
def cached_input_overview(data: bytes | Path, filename: str, sheet: int | str,
                          signature: str = "") -> dict:
    return input_overview(data, filename, sheet)


@st.cache_data(max_entries=2, show_spinner=False)
def cached_preview(data: Path, filename: str, sheet: int | str,
                   signature: str) -> pd.DataFrame:
    return preview_upload(data, filename, sheet, n=20)


@st.cache_data(max_entries=4, show_spinner=False)
def cached_file_hash(path: str, size: int, modified: int) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_signature(data: bytes | Path) -> str:
    if isinstance(data, Path):
        stat = data.stat()
        return f"{data.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"
    return ""


def choice_index(values, selected):
    return values.index(selected) if selected in values else 0


METRIC_LABELS = {
    "exact_match": "Точное совпадение", "fuzzy_mean": "Сходство текста",
    "accuracy": "Доля верных ответов", "f1_macro": "F1 по категориям",
    "MAE": "Средняя абсолютная ошибка", "RMSE": "Средняя квадратичная ошибка",
    "corr": "Корреляция", "field": "Поле", "type": "Тип",
    "n": "Пар для расчёта", "of": "Всего успешных строк", "note": "Примечание",
}
FIELD_TYPE_LABELS = {"text": "Текст", "category": "Категория", "bool": "Да/нет", "number": "Число"}


def saved_project_label(item: dict) -> str:
    saved_at = item.get("saved_at", "")
    try:
        date = datetime.fromisoformat(saved_at).astimezone().strftime("%d.%m %H:%M")
    except ValueError:
        date = "дата неизвестна"
    state = "Черновик" if item.get("is_draft") else "Сохранён"
    filename = item.get("filename") or "без файла"
    return f"{item['name']} · {state} · {filename} · {date}"


def format_local_time(value: str) -> str:
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%d.%m.%Y %H:%M")
    except (TypeError, ValueError):
        return "время неизвестно"


def format_duration(seconds: float) -> str:
    seconds = max(1, int(round(seconds)))
    if seconds < 60:
        return f"около {seconds} с"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"около {minutes} мин"
    hours = seconds / 3600
    return f"около {hours:.1f} ч"


def count_label(value: int, one: str, few: str, many: str) -> str:
    ending = value % 100
    if 11 <= ending <= 14:
        return many
    if value % 10 == 1:
        return one
    return few if 2 <= value % 10 <= 4 else many


def same_analysis(left: UserProject | None, right: UserProject | None) -> bool:
    """Judge and reference mapping can change without invalidating analysis rows."""
    if left is None or right is None:
        return False
    first = left.model.model_copy(deep=True)
    second = right.model.model_copy(deep=True)
    first.input.ground_truth = {}
    second.input.ground_truth = {}
    return (left.filename == right.filename and left.data == right.data
            and left.prompt == right.prompt and first == second)


def same_analysis_except_limit(left: UserProject | None,
                               right: UserProject | None) -> bool:
    """Return true when only the requested number of rows changed."""
    if left is None or right is None:
        return False
    first = left.model.model_copy(deep=True)
    second = right.model.model_copy(deep=True)
    first.input.ground_truth = {}
    second.input.ground_truth = {}
    first.input.limit = 0
    second.input.limit = 0
    return (left.filename == right.filename and left.data == right.data
            and left.prompt == right.prompt and first == second)


def reusable_analysis_rows(previous_project: UserProject | None,
                           previous_result,
                           current_project: UserProject | None,
                           planned_rows: int) -> int:
    """Count the completed prefix that can be reused after increasing the limit."""
    if (previous_result is None
            or not same_analysis_except_limit(previous_project, current_project)):
        return 0
    previous_limit = int(previous_project.model.input.limit or 0)
    current_limit = int(current_project.model.input.limit or 0)
    if previous_limit == 0 or (current_limit and current_limit < previous_limit):
        return 0
    completed = int(previous_result.costs.get("rows", 0) or 0)
    return max(0, min(completed, int(planned_rows)))

def make_analysis_worker(*, project: UserProject, analysis_project: UserProject,
                         api_key: str, project_id: str, resume_path: Path,
                         previous_project: UserProject | None, previous_result,
                         source_path: str):
    """Bind one immutable launch context for a background worker."""
    def worker(progress_callback, cancelled_callback):
        result = run_project(
            analysis_project, api_key=api_key,
            progress=progress_callback, cancelled=cancelled_callback,
            resume_dir=resume_path,
            previous_project=previous_project,
            previous_result=previous_result,
        )
        saved_id = project_id
        save_warning = ""
        try:
            saved_id = save_project(project, result, project_id=project_id)
        except Exception as exc:
            save_warning = (
                f"Анализ завершён, но проект не сохранился на диск: {exc}. "
                "Скачайте результат ниже."
            )
        return {
            "project": project,
            "result": result,
            "project_id": saved_id,
            "save_warning": save_warning,
            "source_path": source_path,
        }

    return worker


def reset_draft(project: UserProject, workspace_state: str = "new"):
    st.session_state["draft"] = project
    st.session_state["revision"] += 1
    st.session_state["last_result"] = None
    st.session_state["last_project"] = None
    st.session_state["project_archive"] = None
    st.session_state["result_archive"] = None
    st.session_state["api_key"] = ""
    st.session_state["project_id"] = None
    st.session_state["autosave_fingerprint"] = None
    st.session_state["workspace_state"] = workspace_state
    st.session_state["seed_autosave_fingerprint"] = workspace_state in {"saved", "draft"}


def autosave_fingerprint(widgets: dict, filename: str, data: bytes | Path) -> str:
    return hashlib.sha256(
        json.dumps(widgets, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
        + filename.encode("utf-8") + (file_signature(data).encode("utf-8")
                                      if isinstance(data, Path) else hashlib.sha256(data).digest())
    ).hexdigest()


def autosave(base: UserProject, filename: str, data: bytes | Path):
    running = analysis_job_snapshot(st.session_state.get("analysis_job_id"))
    if running and running["status"] in {"queued", "running", "stopping"}:
        return
    widgets = {key: value for key, value in st.session_state.items()
               if key.startswith("cfg_") and (f"_{rev}_" in key or key.endswith(f"_{rev}"))}
    if not (data or st.session_state.get("project_id") or
            widgets.get(f"cfg_name_{rev}", base.name) != "Новый проект"):
        return
    fingerprint = autosave_fingerprint(widgets, filename, data)
    if st.session_state.pop("seed_autosave_fingerprint", False):
        st.session_state["autosave_fingerprint"] = fingerprint
        return
    if st.session_state.get("autosave_fingerprint") == fingerprint:
        return
    st.session_state["project_id"] = save_draft_state(
        base, widgets, filename, data, st.session_state.get("project_id"), rev)
    st.session_state["autosave_fingerprint"] = fingerprint
    st.session_state["workspace_state"] = "draft"


def open_local_project(project_id: str):
    path = PROJECTS_DIR / project_id
    if (path / "project.json").is_file():
        saved_draft, saved_result = load_saved_project(project_id)
    else:
        saved_draft, saved_result = None, None
    restored_draft = (path / "draft.json").is_file()
    if restored_draft:
        current, widgets, old_revision = load_draft_state(project_id)
        reset_draft(current, "draft")
        revision = st.session_state["revision"]
        for key, value in widgets.items():
            updated = key.replace(f"_{old_revision}_", f"_{revision}_", 1)
            if updated == key and key.endswith(f"_{old_revision}"):
                updated = key[:-len(str(old_revision))] + str(revision)
            st.session_state[updated] = value
    elif saved_draft is not None:
        reset_draft(saved_draft, "saved")
    else:
        raise ValueError("Нет сохранённых настроек проекта.")
    st.session_state["project_id"] = project_id
    st.session_state["last_result"] = saved_result
    st.session_state["last_project"] = saved_draft if saved_result else None
    st.session_state["result_archive"] = (
        bundle_filename(saved_draft.name), export_project(saved_draft, saved_result)
    ) if saved_result and not isinstance(saved_draft.data, Path) else None
    if restored_draft:
        saved_name = saved_draft.filename if saved_draft else "сохранённой версии нет"
        if saved_draft and current.filename != saved_name:
            st.session_state["project_notice"] = (
                f"Открыт черновик с файлом «{current.filename}». Последняя сохранённая версия "
                f"использовала «{saved_name}»; прежний результат относится к ней."
            )
        else:
            st.session_state["project_notice"] = "Открыт автоматически сохранённый черновик проекта."


if "draft" not in st.session_state:
    st.session_state["draft"] = blank_project()
    st.session_state["revision"] = 0
    st.session_state["workspace_state"] = "new"
if st.session_state.pop("clear_key", False):
    st.session_state["api_key"] = ""

draft: UserProject = st.session_state["draft"]
rev = st.session_state["revision"]
initial_job_snapshot = analysis_job_snapshot(st.session_state.get("analysis_job_id"))
analysis_busy = bool(initial_job_snapshot and initial_job_snapshot["status"] in {
    "queued", "running", "stopping",
})
if pending_source := st.session_state.pop("pending_local_source", None):
    if pending_source["revision"] == rev:
        st.session_state[f"cfg_local_csv_{rev}"] = pending_source["path"]
if pending_judge := st.session_state.pop("pending_judge_settings", None):
    if pending_judge["revision"] == rev:
        proposed = pending_judge["config"]
        st.session_state[f"cfg_criterion_count_{rev}"] = len(proposed.criteria)
        for index, criterion in enumerate(proposed.criteria):
            st.session_state[f"cfg_criterion_name_{rev}_{index}"] = criterion.name
            st.session_state[f"cfg_criterion_prompt_{rev}_{index}"] = criterion.prompt
        st.session_state[f"cfg_judge_verdict_prompt_{rev}"] = proposed.verdict_prompt
        st.session_state[f"cfg_judge_options_{rev}"] = "\n".join(proposed.verdict_options)
        st.session_state[f"cfg_judge_thresholds_{rev}"] = ""
        st.session_state["project_notice"] = "Критерии предложены моделью. Проверьте и измените их при необходимости."

st.title("Конструктор анализа таблиц")
st.caption("Настройте анализ без кода. Таблицы, проекты и результаты остаются на этом компьютере.")
st.markdown("""<style>
    .block-container { max-width: 1240px; padding-top: 2.25rem; padding-bottom: 4rem; }
    h1, h2, h3 { letter-spacing: -0.025em; color: #111827; }
    h1 { font-weight: 750; margin-bottom: .35rem; }
    [data-testid="stCaptionContainer"], .stCaption { color: #526176; }
    [data-testid="stMetric"] { background: #f7f9fc; border: 1px solid #dce3ed;
        border-radius: 12px; padding: 15px 18px; }
    [data-testid="stMetricValue"] { color: #101828; }
    [data-testid="stTabs"] [role="tablist"] { overflow-x: auto; overflow-y: hidden;
        flex-wrap: nowrap; scrollbar-width: thin; }
    [data-testid="stTabs"] button { font-weight: 600; padding-left: .85rem; padding-right: .85rem;
        white-space: nowrap; flex: 0 0 auto; }
    [data-testid="stSidebar"] { border-right: 1px solid #dce3ed; background: #f7f9fc; }
    [data-testid="stAlert"] { border-radius: 10px; }
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small { display: none; }
    [data-testid="stFileUploaderDropzoneInstructions"] div::before {
        content: "Перетащите файл сюда"; display: block; color: #172033; font-weight: 600;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] div::after {
        content: "CSV или XLSX, до 50 МБ"; display: block; color: #526176; font-size: .82rem;
    }
    [data-testid="stFileUploaderDropzone"] button { font-size: 0; }
    [data-testid="stFileUploaderDropzone"] button::after { content: "Выбрать файл"; font-size: .875rem; }
    .project-context { display: flex; flex-wrap: wrap; gap: .65rem 1.4rem; align-items: center;
        margin: 1.15rem 0 .75rem; padding: .9rem 1rem; background: #f7f9fc;
        border: 1px solid #dce3ed; border-radius: 12px; color: #344054; }
    .project-context strong { color: #101828; }
    .state-badge { display: inline-flex; align-items: center; padding: .22rem .62rem;
        border-radius: 999px; background: #fff4d6; color: #7a4b00; font-size: .82rem; font-weight: 650; }
    .state-badge.saved { background: #e8f7ee; color: #17623a; }
    .state-badge.new { background: #eaf2ff; color: #174ea6; }
    .field-summary { padding: .7rem .85rem; margin: .35rem 0 .8rem; border-left: 3px solid #2563eb;
        background: #f7f9fc; color: #344054; border-radius: 0 8px 8px 0; }
    @media (max-width: 760px) {
        .block-container { padding: 1.1rem .8rem 3rem; }
        .project-context { display: grid; grid-template-columns: minmax(0, 1fr); gap: .45rem; }
        .project-context span { min-width: 0; overflow-wrap: anywhere; }
        [data-testid="stTabs"] button { padding-left: .65rem; padding-right: .65rem; }
        [data-testid="stMetric"] { padding: 12px 14px; }
    }
    </style>""", unsafe_allow_html=True)
if notice := st.session_state.pop("project_notice", None):
    st.success(notice)
if warning := st.session_state.pop("project_warning", None):
    st.warning(warning)

with st.sidebar:
    st.subheader("Мои проекты")
    saved_projects = list_saved_projects()
    if saved_projects:
        saved_by_id = {item["id"]: item for item in saved_projects}
        selected_id = st.selectbox(
            "Сохранённые проекты", list(saved_by_id),
            format_func=lambda item_id: saved_project_label(saved_by_id[item_id]))
        if st.button("Открыть сохранённый проект", disabled=analysis_busy):
            try:
                open_local_project(selected_id)
                st.rerun()
            except Exception as exc:
                st.error(f"Не удалось открыть проект: {exc}")
        selected_meta = saved_by_id[selected_id]
        if selected_meta.get("is_draft"):
            st.caption("У проекта есть автосохранённые изменения. При открытии будет восстановлен черновик.")
    else:
        st.caption("Сохранённых проектов пока нет.")
    if st.button("Создать новый проект", disabled=analysis_busy):
        reset_draft(blank_project())
        st.rerun()
    if analysis_busy:
        st.info("Идёт анализ. Остановите или дождитесь его завершения перед сменой проекта.")
    st.caption("Проекты находятся на этом компьютере. API-ключ в них не записывается.")
    st.caption(f"Хранилище: {PROJECTS_DIR}")
    with st.expander("Импорт ZIP и шаблоны"):
        imported = st.file_uploader("Архив проекта ZIP (до 50 МБ)", type=["zip"],
                                    key=f"bundle_{rev}")
        if st.button("Загрузить проект", disabled=imported is None or analysis_busy):
            try:
                reset_draft(import_project(imported.getvalue()))
                st.rerun()
            except Exception as exc:
                st.error(f"Не удалось открыть проект: {exc}")
        templates = ["Пустой проект"] + list_profiles()
        template = st.selectbox("Начать с шаблона", templates)
        if st.button("Применить шаблон", disabled=analysis_busy):
            reset_draft(blank_project() if template == "Пустой проект" else template_project(template))
            st.rerun()
        st.caption("После импорта введите API-ключ перед запуском.")

context_name = str(st.session_state.get(f"cfg_name_{rev}", draft.name)).strip() or "Новый проект"
context_filename, context_data = draft.filename, draft.data
uploaded_state = st.session_state.get(f"data_{rev}")
local_state = str(st.session_state.get(f"cfg_local_csv_{rev}", "")).strip().strip('"')
if uploaded_state is not None:
    context_filename, context_data = uploaded_state.name, uploaded_state.getvalue()
elif local_state:
    context_data = Path(local_state).expanduser()
    context_filename = context_data.name
context_rows = None
context_overview = None
if context_data and context_filename:
    try:
        context_sheet = st.session_state.get(f"cfg_sheet_{rev}", draft.model.input.sheet)
        context_overview = cached_input_overview(
            context_data, context_filename, context_sheet, file_signature(context_data))
        context_rows = context_overview["rows"]
    except Exception:
        pass
workspace_state = st.session_state.get("workspace_state", "new")
state_label = {"saved": "Сохранённая версия", "draft": "Черновик",
               "new": "Новый проект"}.get(workspace_state, "Черновик")
state_class = "saved" if workspace_state == "saved" else "new" if workspace_state == "new" else ""
rows_label = (("≈ " if context_overview and not context_overview.get("rows_exact", True) else "")
              + f"{context_rows:,}".replace(",", " ") + " строк"
              if context_rows is not None else "строки не определены")
st.markdown(
    f'<div class="project-context"><span><strong>{html.escape(context_name)}</strong></span>'
    f'<span>Файл: <strong>{html.escape(context_filename or "не выбран")}</strong></span>'
    f'<span>{rows_label}</span><span class="state-badge {state_class}">{state_label}</span></div>',
    unsafe_allow_html=True,
)
TAB_NAMES = ["Таблица", "Модель", "Задача", "Запуск", "Судья", "Метрики"]


def keep_tab(tab_name: str):
    st.session_state["active_tab"] = tab_name


legacy_tab = st.session_state.pop("tab_after_action", None)
if legacy_tab in TAB_NAMES:
    st.session_state["active_tab"] = legacy_tab
steps = st.tabs(TAB_NAMES, default=st.session_state.get("active_tab", TAB_NAMES[0]))

with steps[0]:
    st.subheader("Таблица")
    project_name = st.text_input("Название проекта", value=draft.name, key=f"cfg_name_{rev}")
    uploaded = st.file_uploader("Загрузить CSV или XLSX (до 50 МБ)",
                                type=["csv", "xlsx"], key=f"data_{rev}")
    local_csv = st.text_input("Большой CSV: путь к файлу на этом компьютере",
                              value=str(draft.data) if isinstance(draft.data, Path) else "",
                              placeholder=r"C:\data\table.csv", key=f"cfg_local_csv_{rev}",
                              help="CSV больше 50 МБ читается с исходного пути порциями. В projects/ сохраняются настройки и ссылка на файл, без копии CSV.")
    if uploaded is not None:
        filename, data = uploaded.name, uploaded.getvalue()
    elif local_csv.strip():
        local_source = Path(local_csv.strip().strip('"')).expanduser()
        filename, data = local_source.name, local_source
    elif draft.data:
        filename, data = draft.filename, draft.data
        st.caption(f"Файл из проекта: {filename}. Выберите новый файл выше, чтобы заменить его.")
    else:
        filename, data = "", b""

    if not data:
        st.info("Загрузите таблицу или откройте сохранённый проект, затем настройте анализ.")
        try:
            autosave(draft, filename, data)
        except Exception as exc:
            st.warning(f"Черновик пока не сохранён: {exc}")
        st.stop()

    try:
        sheets = sheet_names(data, filename)
        if sheets:
            sheet = st.selectbox("Лист Excel", sheets,
                                 index=choice_index(sheets, draft.model.input.sheet), key=f"cfg_sheet_{rev}")
        else:
            sheet = 0
        preview = (cached_preview(data, filename, sheet, file_signature(data))
                   if isinstance(data, Path) else preview_upload(data, filename, sheet))
    except Exception as exc:
        st.error(f"Не удалось прочитать таблицу: {exc}")
        st.stop()

    input_columns = list(preview.columns)
    st.caption(
        f"Первые {len(preview)} {count_label(len(preview), 'строка', 'строки', 'строк')} таблицы · "
        f"{len(input_columns)} {count_label(len(input_columns), 'колонка', 'колонки', 'колонок')}"
    )
    st.dataframe(preview.head(20), hide_index=True, width="stretch")
    if isinstance(data, Path):
        st.caption("В памяти хранится образец до 5 000 строк; таблица выше показывает первые 20.")
    inputs = st.multiselect("Какие колонки анализировать?", input_columns,
                            default=[x for x in draft.model.input.input_fields if x in input_columns],
                            help="Выберите колонки с содержимым для анализа. Например, «текст обращения». Колонку с номером строки обычно выбирать не нужно.",
                            key=f"cfg_inputs_{rev}")


with steps[1]:
    st.subheader("Модель и объём анализа")
    provider_values = ["mock", "openai"]
    provider = st.selectbox("Режим", provider_values,
                            index=choice_index(provider_values, draft.model.provider),
                            format_func=lambda value: "Пробный запуск без API" if value == "mock" else "Моя модель через API",
                            key=f"cfg_provider_{rev}")
    if provider == "mock":
        st.info("Пробный режим проверяет работу приложения. Ответы в нём случайные и не подходят для реального анализа.")
        model_name = draft.model.model
        api_key = ""
        base_url = draft.model.base_url or ""
    else:
        st.info("При запуске выбранные колонки таблицы и API-ключ будут отправлены выбранному провайдеру модели.")
        model_name = st.text_input("Название модели", value=draft.model.model,
                                   key=f"cfg_model_{rev}",
                                   help="Введите точный идентификатор модели в вашем API.")
        api_key = st.text_input("API-ключ модели", type="password", key="api_key",
                                help="Нужен только для запуска через API. В проекте и ZIP не сохраняется.")
        base_url = st.text_input("Адрес API (Base URL)", value=draft.model.base_url or "",
                                 help="Оставьте пустым для стандартного адреса OpenAI.",
                                 key=f"cfg_base_url_{rev}")
        if st.button("Проверить подключение к модели", type="primary",
                     on_click=keep_tab, args=(TAB_NAMES[1],)):
            try:
                model_for_check = draft.model.model_copy(deep=True)
                model_for_check.provider = "openai"
                model_for_check.model = model_name.strip()
                model_for_check.base_url = base_url.strip() or None
                model_for_check.timeout = st.session_state.get(f"cfg_timeout_{rev}", float(draft.model.timeout))
                check_connection(model_for_check, api_key)
                st.success("Соединение с моделью работает.")
            except Exception as exc:
                st.error(str(exc))
    st.markdown("#### Объём обработки")
    volume_left, volume_right = st.columns(2)
    with volume_left:
        limit = st.number_input("Всего строк для анализа (0 = все)", min_value=0,
                                value=int(st.session_state.get(f"cfg_limit_{rev}",
                                                               draft.model.input.limit)),
                                key=f"cfg_limit_{rev}",
                                help="Это ограничение общего числа строк. Например, 40 обработает только первые 40 строк.")
    with volume_right:
        if filename.lower().endswith(".xlsx"):
            st.number_input("Строк в порции CSV", min_value=0, value=0,
                            disabled=True, key=f"cfg_chunk_excel_{rev}")
            chunk_size = 0
        else:
            local_csv_mode = isinstance(data, Path)
            data_size = data.stat().st_size if local_csv_mode else len(data)
            large_csv = local_csv_mode and data_size > 50 * 1024 * 1024
            safe_chunk = (int((context_overview or {}).get("recommended_chunk_rows", 5_000))
                          if large_csv else 5_000)
            suggested_chunk = safe_chunk if local_csv_mode or data_size > 10 * 1024 * 1024 else 0
            chunk_size = st.number_input("Строк в порции CSV (0 = читать целиком)",
                                         min_value=1 if local_csv_mode else 0,
                                         value=int(st.session_state.get(f"cfg_chunk_{rev}",
                                                                        draft.model.chunk_size or suggested_chunk)),
                                         step=1 if safe_chunk < 500 else 500, key=f"cfg_chunk_{rev}",
                                         help=(f"Для этого файла рекомендуется не больше {safe_chunk} строк на порцию "
                                               "(ориентир около 32 МБ). Размер порции не ограничивает общий анализ."
                                               if large_csv else
                                               "5 000 — размер порции при чтении файла. Он не ограничивает общее число обрабатываемых строк."))
            if large_csv:
                average_mb = float((context_overview or {}).get("average_row_bytes", 0)) / 1024 / 1024
                st.caption(f"Средний размер строки по выборке: около {average_mb:.2f} МБ. "
                           f"Во время запуска размер порции будет автоматически ограничен до {safe_chunk} строк.")
    st.caption(f"План: {'все строки' if limit == 0 else f'первые {limit} строк'} · "
               f"{'порции по ' + str(chunk_size) + ' строк' if chunk_size else 'чтение целиком'}. "
               "Размер порции не меняет число строк анализа.")
    if chunk_size > 0:
        st.caption("Результат будет сохранён в CSV. Судья и метрики доступны после анализа.")

    with st.expander("Дополнительные настройки модели и запуска"):
        left, middle = st.columns(2)
        structured_values = ["json_schema", "json_object"]
        with left:
            structured_output = st.selectbox("Формат ответа", structured_values,
                                             index=choice_index(structured_values, draft.model.structured_output),
                                             key=f"cfg_format_{rev}")
            temperature = st.number_input("Температура", min_value=0.0, max_value=2.0,
                                          value=float(draft.model.temperature), step=0.1,
                                          key=f"cfg_temp_{rev}")
            max_tokens = st.number_input("Максимум токенов ответа", min_value=1,
                                         value=draft.model.max_tokens, step=128,
                                         key=f"cfg_tokens_{rev}")
        with middle:
            n_samples = st.number_input("Ответов на одну строку", min_value=1, max_value=10,
                                        value=draft.model.n_samples, key=f"cfg_samples_{rev}")
            workers = st.number_input("Параллельные запросы", min_value=1, max_value=64,
                                      value=draft.model.workers, key=f"cfg_workers_{rev}")
            pack_size = st.number_input("Строк в одном запросе (0/1 = по одной)", min_value=0,
                                        max_value=100, value=draft.model.pack_size,
                                        key=f"cfg_pack_{rev}")
        a, b, c = st.columns(3)
        with a:
            max_retries = st.number_input("Повторные попытки", min_value=0, max_value=20,
                                          value=draft.model.max_retries, key=f"cfg_retries_{rev}")
            timeout = st.number_input("Таймаут запроса, с", min_value=1.0,
                                      value=float(draft.model.timeout), key=f"cfg_timeout_{rev}")
        with b:
            backoff = st.number_input("Основа задержки повторов", min_value=1.0,
                                      value=float(draft.model.backoff_base), key=f"cfg_backoff_{rev}")
            rate_limit = st.number_input("Лимит запросов в минуту (0 = без лимита)", min_value=0,
                                         value=draft.model.rate_limit_rpm, key=f"cfg_rpm_{rev}")
        with c:
            preflight = st.checkbox("Проверить подключение перед запуском", value=draft.model.preflight,
                                    key=f"cfg_preflight_{rev}")
            input_price = st.number_input("Цена 1K входных токенов, USD", min_value=0.0,
                                          value=float(draft.model.pricing.input_per_1k),
                                          format="%.6f", key=f"cfg_price_in_{rev}")
            output_price = st.number_input("Цена 1K выходных токенов, USD", min_value=0.0,
                                           value=float(draft.model.pricing.output_per_1k),
                                           format="%.6f", key=f"cfg_price_out_{rev}")



with steps[2]:
    st.subheader("Задача анализа")
    presets = {
        "Свои настройки": None,
        "Задача с ИИ": None,
        "Краткое резюме": ("Кратко перескажи содержание.\n\n{inputs}", "Резюме", "Сформулируй основную мысль в одном предложении."),
        "Тема обращения": ("Определи тему обращения.\n\n{inputs}", "Тема", "Назови тему обращения двумя-тремя словами."),
        "Тональность": ("Определи тональность текста.\n\n{inputs}", "Тональность", "Ответь одним словом: позитивная, нейтральная или негативная."),
    }
    preset_name = st.selectbox("Начать с готовой задачи", list(presets),
                               key=f"cfg_task_preset_{rev}",
                               on_change=keep_tab, args=(TAB_NAMES[2],))
    if preset_name == "Задача с ИИ":
        st.info("Опишите результат своими словами. По нажатию кнопки модели будут отправлены "
                "только выбранные колонки из первых 5–10 строк таблицы. Полученные настройки можно изменить.")
        ai_goal = st.text_area("Что нужно проанализировать и получить?",
                               placeholder="Например: определить тему обращения и кратко описать проблему клиента",
                               key=f"cfg_ai_goal_{rev}")
        ai_rows = st.slider("Строк в образце", 5, 10, 5, key=f"cfg_ai_rows_{rev}")
        with st.expander("Посмотреть образец перед отправкой"):
            st.dataframe(preview[inputs].head(ai_rows) if inputs else preview.head(ai_rows),
                         hide_index=True, width="stretch")
            st.caption("Модель получит выбранные колонки; содержимое каждой ячейки ограничено 600 символами.")
        if st.button("Создать задачу с ИИ", type="primary",
                     on_click=keep_tab, args=(TAB_NAMES[2],)):
            try:
                model_for_generation = draft.model.model_copy(deep=True)
                model_for_generation.provider = provider
                model_for_generation.model = model_name.strip()
                model_for_generation.base_url = base_url.strip() or None
                model_for_generation.timeout = timeout
                model_for_generation.max_tokens = int(max_tokens)
                with st.spinner("Модель составляет промпт и поля по образцу таблицы..."):
                    generated = generate_task_from_sample(
                        ai_goal, data, filename, sheet, inputs,
                        model_for_generation, api_key, ai_rows)
                st.session_state[f"cfg_header_{rev}"] = generated.header
                st.session_state[f"cfg_field_count_{rev}"] = len(generated.columns)
                st.session_state[f"cfg_example_count_{rev}"] = len(generated.examples)
                for index, field in enumerate(generated.columns):
                    st.session_state[f"cfg_field_name_{rev}_{index}"] = field.name
                    st.session_state[f"cfg_field_type_{rev}_{index}"] = field.type
                    st.session_state[f"cfg_field_source_{rev}_{index}"] = field.source
                    st.session_state[f"cfg_field_prompt_{rev}_{index}"] = field.prompt
                    st.session_state[f"cfg_field_inputs_{rev}_{index}"] = field.inputs or []
                    st.session_state[f"cfg_gt_{rev}_{index}"] = "—"
                    if field.type == "category":
                        st.session_state[f"cfg_field_options_{rev}_{index}"] = "\n".join(field.options or [])
                    if field.type == "number":
                        bounds = field.range or [0, 10]
                        st.session_state[f"cfg_field_min_{rev}_{index}"] = float(bounds[0])
                        st.session_state[f"cfg_field_max_{rev}_{index}"] = float(bounds[1])
                for index, example in enumerate(generated.examples):
                    for input_name in inputs:
                        st.session_state[f"cfg_example_input_{rev}_{index}_{input_name}"] = str(
                            example.inputs.get(input_name, ""))
                    for field_index, field in enumerate(generated.columns):
                        value = example.outputs.get(field.name)
                        key = f"cfg_example_output_{rev}_{index}_{field_index}_{field.type}"
                        st.session_state[key] = value
                st.session_state["project_notice"] = "Задача создана по образцу таблицы. Проверьте и при необходимости измените поля и примеры."
                st.session_state["active_tab"] = TAB_NAMES[2]
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
    if st.button("Применить задачу", type="primary",
                 disabled=preset_name in {"Свои настройки", "Задача с ИИ"},
                 on_click=keep_tab, args=(TAB_NAMES[2],)):
        preset = presets[preset_name]
        st.session_state[f"cfg_header_{rev}"] = preset[0]
        st.session_state[f"cfg_field_count_{rev}"] = 1
        st.session_state[f"cfg_field_name_{rev}_0"] = preset[1]
        st.session_state[f"cfg_field_type_{rev}_0"] = "text"
        st.session_state[f"cfg_field_source_{rev}_0"] = "llm"
        st.session_state[f"cfg_field_prompt_{rev}_0"] = preset[2]
        st.session_state[f"cfg_example_count_{rev}"] = 0
        st.session_state["active_tab"] = TAB_NAMES[2]
        st.rerun()
    st.caption("Опишите общую задачу и колонки результата. Маркер {inputs} будет заменён значениями выбранных колонок.")
    header = st.text_area("Общая инструкция для модели", value=draft.prompt.header, height=130,
                          help="Вставьте {inputs} там, где должны появиться значения строки.",
                          key=f"cfg_header_{rev}")
    field_count = st.number_input("Сколько колонок добавить к результату?", min_value=1, max_value=30,
                                   value=max(1, len(draft.prompt.columns)), key=f"cfg_field_count_{rev}")
    summary_fields = []
    for index in range(int(field_count)):
        existing = draft.prompt.columns[index] if index < len(draft.prompt.columns) else None
        summary_name = st.session_state.get(
            f"cfg_field_name_{rev}_{index}", existing.name if existing else f"Поле {index + 1}")
        summary_type = st.session_state.get(
            f"cfg_field_type_{rev}_{index}", existing.type if existing else "text")
        summary_fields.append(
            f"{html.escape(str(summary_name or f'Поле {index + 1}'))} · {FIELD_TYPE_LABELS.get(summary_type, summary_type)}")
    st.markdown('<div class="field-summary"><strong>Колонки результата:</strong> ' +
                ' &nbsp;·&nbsp; '.join(summary_fields) + '</div>', unsafe_allow_html=True)
    field_rows = []
    for index in range(int(field_count)):
        existing = draft.prompt.columns[index] if index < len(draft.prompt.columns) else None
        with st.expander(f"Поле {index + 1}", expanded=index == 0):
            a, b, c = st.columns(3)
            with a:
                field_name = st.text_input("Название поля", value=existing.name if existing else "",
                                           key=f"cfg_field_name_{rev}_{index}")
            with b:
                types = ["text", "category", "bool", "number"]
                field_type = st.selectbox("Тип", types,
                                          index=choice_index(types, existing.type if existing else "text"),
                                          format_func=lambda value: {"text": "Текст", "category": "Категория", "bool": "Да/нет", "number": "Число"}[value],
                                          key=f"cfg_field_type_{rev}_{index}")
            with c:
                sources = ["llm", "regex"]
                source = st.selectbox("Источник", sources,
                                      index=choice_index(sources, existing.source if existing else "llm"),
                                      format_func=lambda value: "Ответ модели" if value == "llm" else "По регулярному выражению",
                                      key=f"cfg_field_source_{rev}_{index}")
            prompt = st.text_area("Промпт для поля", value=existing.prompt if existing else "",
                                  key=f"cfg_field_prompt_{rev}_{index}")
            field_inputs = st.multiselect("Колонки только для этого поля (пусто = общие)",
                                          input_columns,
                                          default=[x for x in (existing.inputs or []) if x in input_columns]
                                          if existing else [], key=f"cfg_field_inputs_{rev}_{index}")
            row = {"name": field_name.strip(), "type": field_type, "source": source,
                   "prompt": prompt, "inputs": field_inputs or None}
            if field_type == "category":
                options_text = st.text_area("Допустимые значения — по одному на строку",
                                            value="\n".join(existing.options or []) if existing else "",
                                            key=f"cfg_field_options_{rev}_{index}")
                row["options"] = [x.strip() for x in options_text.splitlines() if x.strip()]
            if field_type == "number":
                lower, upper = st.columns(2)
                bounds = existing.range if existing and existing.range else [0.0, 10.0]
                with lower:
                    minimum = st.number_input("Минимум", value=float(bounds[0]),
                                              key=f"cfg_field_min_{rev}_{index}")
                with upper:
                    maximum = st.number_input("Максимум", value=float(bounds[1]),
                                              key=f"cfg_field_max_{rev}_{index}")
                row["range"] = [minimum, maximum]
            if source == "regex":
                row["pattern"] = st.text_input("Регулярное выражение",
                                                value=existing.pattern or "" if existing else "",
                                                key=f"cfg_field_regex_{rev}_{index}")
            field_rows.append(row)

    st.subheader("Примеры для модели (необязательно)")
    st.caption("Добавьте пример входа и ожидаемого ответа, если модели нужны образцы.")
    example_count = st.number_input("Количество примеров", min_value=0, max_value=10,
                                     value=len(draft.prompt.examples), key=f"cfg_example_count_{rev}")
    example_rows = []
    for index in range(int(example_count)):
        existing = draft.prompt.examples[index] if index < len(draft.prompt.examples) else None
        with st.expander(f"Пример {index + 1}"):
            ex_inputs = {}
            for field in inputs:
                ex_inputs[field] = st.text_area(
                    f"Вход: {field}", value=existing.inputs.get(field, "") if existing else "",
                    key=f"cfg_example_input_{rev}_{index}_{field}")
            ex_outputs = {}
            for field_index, row in enumerate(field_rows):
                if row["source"] != "llm":
                    continue
                name = row["name"]
                prior = existing.outputs.get(name) if existing else None
                if prior is None and existing and field_index < len(draft.prompt.columns):
                    prior = existing.outputs.get(draft.prompt.columns[field_index].name)
                key = f"cfg_example_output_{rev}_{index}_{field_index}_{row['type']}"
                if row["type"] == "category" and row.get("options"):
                    choices = row["options"]
                    value = st.selectbox(f"Ожидаемый ответ: {name}", choices,
                                         index=choice_index(choices, prior), key=key)
                elif row["type"] == "bool":
                    value = st.checkbox(f"Ожидаемый ответ: {name}", value=bool(prior), key=key)
                elif row["type"] == "number":
                    value = st.number_input(f"Ожидаемый ответ: {name}",
                                            value=float(prior) if prior is not None else 0.0, key=key)
                else:
                    value = st.text_area(f"Ожидаемый ответ: {name}",
                                         value=str(prior) if prior is not None else "", key=key)
                ex_outputs[name] = value
            example_rows.append({"inputs": ex_inputs, "outputs": ex_outputs})


with steps[4]:
    st.subheader("Судья")
    st.caption("После анализа проверьте выбранное число успешных строк отдельным запросом к модели судьи.")
    judge_preset = st.selectbox("Начать с готовой проверки",
                                ["Свои настройки", "Настроить с ИИ", *JUDGE_PRESETS],
                                key=f"cfg_judge_preset_{rev}",
                                on_change=keep_tab, args=(TAB_NAMES[4],))
    if judge_preset in JUDGE_PRESETS and st.button(
            "Применить шаблон судьи", type="primary",
            on_click=keep_tab, args=(TAB_NAMES[4],)):
        criteria = JUDGE_PRESETS[judge_preset]
        st.session_state[f"cfg_criterion_count_{rev}"] = len(criteria)
        for index, criterion in enumerate(criteria):
            st.session_state[f"cfg_criterion_name_{rev}_{index}"] = criterion["name"]
            st.session_state[f"cfg_criterion_prompt_{rev}_{index}"] = criterion["prompt"]
        st.session_state["active_tab"] = TAB_NAMES[4]
        st.rerun()
    if judge_preset == "Настроить с ИИ":
        st.info("Модель получит выбранные входные колонки и поля результата из 5–10 успешных строк. "
                "Проверьте образец и предложенные критерии перед запуском судьи.")
        judge_goal = st.text_area("Что должен проверять судья?",
                                  placeholder="Например: фактическую точность и полноту ответа",
                                  key=f"cfg_judge_goal_{rev}")
        judge_ai_rows = st.slider("Строк результата в образце", 5, 10, 5,
                                  key=f"cfg_judge_ai_rows_{rev}")
    with st.expander("Настройки судьи"):
        judge_model = st.text_input("Модель судьи", value=draft.judge.model,
                                    key=f"cfg_judge_model_{rev}")
        judge_comments = st.checkbox("Комментарии к оценкам", value=draft.judge.comments,
                                     key=f"cfg_judge_comments_{rev}")
        verdict_mode_values = ["from_scores", "model"]
        verdict_mode = st.selectbox("Способ вынесения вердикта", verdict_mode_values,
                                    index=choice_index(verdict_mode_values, draft.judge.verdict_mode),
                                    format_func=lambda value: "По баллам критериев" if value == "from_scores"
                                    else "Ответ модели",
                                    key=f"cfg_judge_mode_{rev}")
        verdict_prompt = st.text_area("Промпт для итогового вердикта",
                                      value=draft.judge.verdict_prompt,
                                      key=f"cfg_judge_verdict_prompt_{rev}")
        verdict_options = st.text_area("Варианты вердикта — по одному на строку (от лучшего к худшему)",
                                       value="\n".join(draft.judge.verdict_options),
                                       key=f"cfg_judge_options_{rev}")
        verdict_agg_values = ["mean", "min"]
        verdict_agg = st.selectbox("Агрегация баллов", verdict_agg_values,
                                   index=choice_index(verdict_agg_values, draft.judge.verdict_agg),
                                   format_func=lambda value: "Средний балл" if value == "mean"
                                   else "Самый низкий балл",
                                   key=f"cfg_judge_agg_{rev}")
        thresholds = st.text_input("Пороги вердикта через запятую (пусто = автоматически)",
                                   value=", ".join(str(x) for x in draft.judge.verdict_thresholds or []),
                                   key=f"cfg_judge_thresholds_{rev}")
        criterion_count = st.number_input("Количество критериев судьи", min_value=1, max_value=20,
                                          value=max(1, len(draft.judge.criteria)),
                                          key=f"cfg_criterion_count_{rev}")
        criterion_rows = []
        for index in range(int(criterion_count)):
            existing = draft.judge.criteria[index] if index < len(draft.judge.criteria) else None
            a, b = st.columns([1, 3])
            with a:
                criterion_name = st.text_input(f"Критерий {index + 1}",
                                               value=existing.name if existing else "",
                                               key=f"cfg_criterion_name_{rev}_{index}")
            with b:
                criterion_prompt = st.text_input(f"Что оценить по критерию {index + 1}",
                                                 value=existing.prompt if existing else "",
                                                 key=f"cfg_criterion_prompt_{rev}_{index}")
            criterion_rows.append({"name": criterion_name.strip(), "prompt": criterion_prompt})
    judge_sample_count = st.number_input("Сколько строк проверить судьёй?", min_value=1,
                                         value=5, key=f"cfg_judge_sample_n_{rev}")


with steps[5]:
    st.subheader("Метрики")
    st.caption("Сопоставьте поле результата с колонкой эталона в исходной таблице. "
               "Метрики считаются по уже полученному результату без нового запроса к модели.")
    ground_truth = {}
    metric_selection = {}
    for index, row in enumerate(field_rows):
        with st.expander(f"{row['name'] or f'Поле {index + 1}'} · {FIELD_TYPE_LABELS[row['type']]}",
                         expanded=index == 0):
            choices = ["—"] + input_columns
            current = draft.model.input.ground_truth.get(row["name"], "—")
            selected = st.selectbox("Колонка эталона", choices,
                                    index=choice_index(choices, current),
                                    key=f"cfg_gt_{rev}_{index}")
            if selected != "—":
                ground_truth[row["name"]] = selected
            options = list(METRIC_OPTIONS[row["type"]])
            metric_selection[row["name"]] = st.multiselect(
                "Какие метрики считать?", options, default=options,
                format_func=lambda value: METRIC_LABELS[value],
                key=f"cfg_metric_names_{rev}_{index}")



def build_project() -> UserProject:
    model_data = draft.model.model_dump(exclude={"api_key"})
    model_data.update({
        "provider": provider, "model": model_name.strip(), "base_url": base_url.strip() or None,
        "structured_output": structured_output, "temperature": temperature,
        "max_tokens": int(max_tokens), "n_samples": int(n_samples),
        "workers": int(workers), "chunk_size": int(chunk_size), "pack_size": int(pack_size),
        "max_retries": int(max_retries), "timeout": timeout, "backoff_base": backoff,
        "rate_limit_rpm": int(rate_limit), "preflight": preflight,
    })
    model_data["input"].update({
        "file": f"input{Path(filename).suffix.lower()}", "sheet": sheet,
        "id_field": "auto", "input_fields": inputs, "limit": int(limit),
        "ground_truth": ground_truth,
    })
    model_data["pricing"] = {"input_per_1k": input_price, "output_per_1k": output_price}
    model_data["output"].update({"dir": "output", "results_file":
                                  "results.csv" if chunk_size > 0 else "results.xlsx"})
    prompt_data = {"header": header, "columns": field_rows, "examples": example_rows}
    judge_data = draft.judge.model_dump()
    judge_data.update({
        "enabled": False, "model": judge_model,
        "comments": judge_comments, "verdict_mode": verdict_mode,
        "verdict_prompt": verdict_prompt,
        "verdict_options": [x.strip() for x in verdict_options.splitlines() if x.strip()],
        "verdict_agg": verdict_agg,
        "verdict_thresholds": [float(x.strip()) for x in re.split(r"[,;]", thresholds)
                                if x.strip()] or None,
        "criteria": criterion_rows,
    })
    project = UserProject(project_name.strip(), filename, data,
                          ModelConfig.model_validate(model_data),
                          PromptConfig.model_validate(prompt_data),
                          JudgeConfig.model_validate(judge_data))
    validate_project(project)
    return project


try:
    autosave(draft, filename, data)
except Exception as exc:
    st.warning(f"Не удалось сохранить черновик: {exc}")

try:
    current_project = build_project()
    validation_error = None
except Exception as exc:
    current_project = None
    validation_error = str(exc)

with steps[2]:
    with st.expander("Проверить запрос к модели на первой строке"):
        if current_project is None:
            st.warning(f"Сначала заполните настройки: {validation_error}")
        else:
            try:
                for message in preview_prompt(current_project):
                    st.caption(message["role"])
                    st.code(message["content"], language="text")
            except Exception as exc:
                st.warning(f"Не удалось показать запрос: {exc}")



analysis_result = st.session_state.get("last_result")
analysis_ready = (analysis_result is not None and
                  same_analysis(current_project, st.session_state.get("last_project")))
output_hash = None
if analysis_result:
    if analysis_result.output_path:
        output_stat = analysis_result.output_path.stat()
        output_hash = cached_file_hash(str(analysis_result.output_path),
                                       output_stat.st_size, output_stat.st_mtime_ns)
    else:
        output_hash = hashlib.sha256(analysis_result.output_bytes).hexdigest()

with steps[4]:
    if judge_preset == "Настроить с ИИ":
        if analysis_ready:
            with st.expander("Образец результата перед отправкой модели"):
                sample = judge_result_sample(analysis_result, judge_ai_rows)
                shown = list(dict.fromkeys(inputs + [field["name"] for field in field_rows]))
                st.dataframe(sample[[name for name in shown if name in sample]],
                             hide_index=True, width="stretch")
            if st.button("Предложить критерии с ИИ", type="primary",
                         on_click=keep_tab, args=(TAB_NAMES[4],)):
                try:
                    with st.spinner("Модель предлагает критерии судьи..."):
                        proposed = generate_judge_from_sample(judge_goal, current_project,
                                                              analysis_result, api_key, judge_ai_rows)
                    st.session_state["pending_judge_settings"] = {
                        "revision": rev, "config": proposed,
                    }
                    st.session_state["active_tab"] = TAB_NAMES[4]
                    st.rerun()
                except Exception as exc:
                    st.error(connection_error_message(exc) or str(exc))
        else:
            st.info("Сначала запустите анализ, чтобы судья увидел образец результата.")
    if not analysis_ready:
        st.info("Сначала запустите анализ на вкладке «Запуск».")
    else:
        available = int(analysis_result.costs.get("ok", 0))
        st.caption(f"Успешных строк в результате: {available}. Будут проверены первые N из них.")
        checked_count = min(int(judge_sample_count), available)
        if st.button(f"Проверить {checked_count} {count_label(checked_count, 'строку', 'строки', 'строк')} судьёй",
                     type="primary", disabled=available == 0,
                     on_click=keep_tab, args=(TAB_NAMES[4],)):
            try:
                judge_bar = st.progress(0, text=f"Судья: 0 из {checked_count} строк")
                def judge_progress(done, _total):
                    judge_bar.progress(min(done / checked_count, 1.0),
                                       text=f"Судья: {done} из {checked_count} строк")
                with st.spinner("Судья проверяет выбранные строки..."):
                    judged, summary, _ = judge_sample(
                        current_project, analysis_result, api_key, int(judge_sample_count),
                        progress=judge_progress)
                judge_bar.progress(1.0, text=f"Проверка завершена: {checked_count} строк")
                summary["config_sha256"] = hashlib.sha256(json.dumps(
                    current_project.judge.model_dump(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                st.session_state["judge_assessment"] = (output_hash, judged, summary)
                if project_id := st.session_state.get("project_id"):
                    save_assessment(project_id, "judge", output_hash,
                                    judged, summary)
                    save_judge_combined(project_id, analysis_result, judged)
                st.session_state["active_tab"] = TAB_NAMES[4]
                st.rerun()
            except Exception as exc:
                st.error(connection_error_message(exc) or str(exc))
        stored = st.session_state.get("judge_assessment")
        if not stored or stored[0] != output_hash:
            project_id = st.session_state.get("project_id")
            saved = load_assessment(project_id, "judge", output_hash) if project_id else None
            stored = (output_hash, *saved) if saved else None
        if stored:
            _, judged, summary = stored
            current_hash = hashlib.sha256(json.dumps(
                current_project.judge.model_dump(), sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if summary.get("config_sha256") != current_hash:
                st.warning("Настройки судьи изменились после этой проверки. Запустите её снова для новых параметров.")
            st.subheader("Сводка судьи")
            st.caption("Исходные поля, ответы анализа и оценки судьи объединены по идентификатору строки.")
            overview_rows = [{"Показатель": "Проверено строк", "Значение": summary.get("checked_rows", 0)}]
            overview_rows += [{"Показатель": key.removeprefix("avg_judge_").removesuffix("_score") + " · средний балл",
                               "Значение": value} for key, value in summary.items() if key.startswith("avg_judge_")]
            st.dataframe(pd.DataFrame(overview_rows), hide_index=True, width="stretch")
            if summary.get("verdict_counts"):
                st.dataframe(pd.DataFrame([{"Вердикт": key, "Строк": value}
                                            for key, value in summary["verdict_counts"].items()]),
                             hide_index=True, width="stretch")
            histogram = judge_histogram(judged)
            if not histogram.empty and len(histogram.columns):
                st.subheader("Распределение оценок")
                st.bar_chart(histogram)
            st.dataframe(judged, hide_index=True, width="stretch")
            st.download_button("Скачать проверки судьи CSV", judged.to_csv(index=False).encode("utf-8-sig"),
                               file_name="judge_results.csv", mime="text/csv")
            project_id = st.session_state.get("project_id")
            if project_id:
                combined = PROJECTS_DIR / ".assessments" / project_id / (
                    "combined.csv" if analysis_result.mode == "chunk" else "combined.xlsx")
                if combined.is_file():
                    st.caption("Общий результат: все строки анализа; у непроверенных строк поля судьи пустые.")
                    if analysis_result.output_path:
                        st.success(f"Общий файл сохранён: {combined}")
                    else:
                        st.download_button("Скачать все строки с оценками судьи",
                                           combined.read_bytes(), file_name=combined.name,
                                           mime="text/csv" if combined.suffix == ".csv" else
                                                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

with steps[5]:
    if not analysis_ready:
        st.info("Сначала запустите анализ на вкладке «Запуск».")
    else:
        if st.button("Рассчитать метрики", type="primary", disabled=not ground_truth,
                     on_click=keep_tab, args=(TAB_NAMES[5],)):
            try:
                summary_frame, distribution = calculate_metrics(
                    current_project, analysis_result, ground_truth, metric_selection)
                selection_hash = hashlib.sha256(json.dumps(
                    {"mapping": ground_truth, "metrics": metric_selection},
                    sort_keys=True, ensure_ascii=False).encode()).hexdigest()
                metadata = {"table": summary_frame.to_dict("records"),
                            "selection_sha256": selection_hash}
                st.session_state["metrics_assessment"] = (output_hash, distribution, metadata)
                if project_id := st.session_state.get("project_id"):
                    save_assessment(project_id, "metrics", output_hash,
                                    distribution, metadata)
                st.session_state["active_tab"] = TAB_NAMES[5]
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        stored = st.session_state.get("metrics_assessment")
        if not stored or stored[0] != output_hash:
            project_id = st.session_state.get("project_id")
            saved = load_assessment(project_id, "metrics", output_hash) if project_id else None
            stored = (output_hash, *saved) if saved else None
        if stored:
            _, distribution, metadata = stored
            current_hash = hashlib.sha256(json.dumps(
                {"mapping": ground_truth, "metrics": metric_selection},
                sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            if metadata.get("selection_sha256") != current_hash:
                st.warning("Выбор метрик изменился после расчёта. Нажмите «Рассчитать метрики» снова.")
            st.subheader("Сводные метрики")
            summary_frame = pd.DataFrame(metadata["table"])
            readable = summary_frame.rename(columns=METRIC_LABELS)
            st.dataframe(readable, hide_index=True, width="stretch")
            if not distribution.empty:
                chart_field = st.selectbox("Гистограмма для поля", distribution["field"].unique(),
                                           key=f"metric_chart_field_{rev}")
                chosen = distribution[distribution["field"] == chart_field]
                st.caption(f"Распределение по строкам: {chosen['measure'].iloc[0]}")
                values = pd.to_numeric(chosen["value"], errors="coerce").dropna()
                if "count" in chosen.columns:
                    chart = chosen.loc[values.index, ["value", "count"]].copy()
                    chart["value"] = pd.to_numeric(chart["value"], errors="coerce")
                    chart = chart.dropna().sort_values("value")
                    if not chart.empty:
                        st.bar_chart(pd.DataFrame(
                            {"Строк": chart["count"].astype(int).values},
                            index=chart["value"].map(lambda value: f"{value:g}")
                        ))
                elif not values.empty:
                    counts = values.value_counts().sort_index() if values.nunique() <= 5 else pd.cut(
                        values, bins=10, include_lowest=True, duplicates="drop").value_counts().sort_index()
                    st.bar_chart(pd.DataFrame({"Строк": counts.values}, index=counts.index.astype(str)))
            st.download_button("Скачать сводку метрик CSV",
                               readable.to_csv(index=False).encode("utf-8-sig"),
                               file_name="metrics_summary.csv", mime="text/csv")

with steps[3]:
    st.subheader("Перед запуском")
    if current_project is None:
        st.warning(f"Исправьте настройки: {validation_error}")
    else:
        try:
            overview = cached_input_overview(data, filename, sheet, file_signature(data))
            estimate_basis = (int(limit) if int(limit) and not overview.get("rows_exact", True)
                              else overview["rows"])
            estimate = estimate_run(current_project, estimate_basis)
            previous_result = st.session_state.get("last_result")
            previous_project = st.session_state.get("last_project")
            reusable_rows = reusable_analysis_rows(
                previous_project, previous_result, current_project, estimate["rows"])
            remaining_rows = max(estimate["rows"] - reusable_rows, 0)
            remaining_estimate = estimate_run(current_project, remaining_rows)
            with st.container(border=True):
                st.markdown(f"**{project_name}** · файл `{filename}`")
                a, b, c, d = st.columns(4)
                rows_prefix = "" if overview.get("rows_exact", True) else "≈ "
                a.metric("Строк в файле" if overview.get("rows_exact", True) else "Оценка строк",
                         rows_prefix + f"{overview['rows']:,}".replace(",", " "))
                b.metric("Всего в результате", f"{estimate['rows']:,}".replace(",", " "))
                c.metric("Уже готово", f"{reusable_rows:,}".replace(",", " "))
                d.metric("Новых запросов", f"{remaining_estimate['requests']:,}".replace(",", " "))
                if reusable_rows:
                    st.success(
                        f"Будут использованы {reusable_rows} готовых строк; "
                        f"модель обработает только оставшиеся {remaining_rows}.")
                previous_latency = (previous_result.costs.get("avg_latency_s", 0)
                                    if previous_result is not None else 0)
                if previous_latency and remaining_estimate["requests"]:
                    seconds = remaining_estimate["requests"] * previous_latency / max(int(workers), 1)
                    st.caption(f"Ориентировочное время по скорости прошлого запуска: {format_duration(seconds)}. "
                               "Фактическое время зависит от ограничений API.")
                else:
                    st.caption("Время выполнения зависит от скорости и ограничений выбранного API.")
            if not overview.get("rows_exact", True):
                st.info(f"Для быстрого открытия количество строк оценено по первым "
                        f"{overview.get('sampled_rows', 0)} строкам. Точное число появится после анализа.")
            elif 0 < int(limit) < overview["rows"]:
                st.warning(f"Сейчас будет обработано только {estimate['rows']} из {overview['rows']} строк: "
                           f"установлен лимит {limit}. Чтобы обработать весь файл, "
                           "поставьте 0 в поле «Всего строк для анализа» на вкладке «Модель».")
            elif int(limit) > overview["rows"]:
                st.warning(f"В файле «{filename}» только {overview['rows']} строк, "
                           f"поэтому лимит {limit} не добавит строк для анализа. "
                           "Если ожидали другую таблицу, откройте нужный проект или загрузите файл "
                           "на вкладке «Таблица».")
            if filename.lower().endswith(".csv") and overview["rows"] > 5_000 and chunk_size == 0:
                st.info("Большой CSV сейчас читается целиком. На вкладке «Модель» укажите "
                        "«Строк в порции CSV» = 5 000, чтобы читать файл частями.")
            missing = sum(overview["missing"].get(field, 0) for field in inputs)
            missing_scope = ("во всём файле" if overview.get("rows_exact", True)
                             else f"в первых {overview.get('sampled_rows', 0)} строках")
            st.caption(f"Колонки: {', '.join(inputs)} · "
                       f"модель: {'пробный режим' if provider == 'mock' else model_name} · "
                       f"пустых значений {missing_scope}: {missing}")
            if provider != "mock" and (input_price > 0 or output_price > 0):
                st.info(f"Оценка затрат: около ${remaining_estimate['cost_usd']:.4f} по указанным ценам. "
                        "Фактическая стоимость зависит от токенов и ответов модели.")
            elif provider != "mock":
                st.caption("Стоимость не рассчитана: укажите тарифы модели в дополнительных настройках.")
        except Exception as exc:
            st.warning(f"Не удалось оценить объём работы: {exc}")
    st.divider()
    st.caption("Конфиги и последний результат сохраняются в projects/. Для большого локального CSV сохраняется ссылка на исходный файл без создания копии. API-ключ используется только при запуске.")
    active_project_id = st.session_state.get("project_id")
    analysis_job_id = st.session_state.get("analysis_job_id")
    if not analysis_job_id and active_project_id:
        existing_job = analysis_job_snapshot(active_project_id)
        if existing_job is not None:
            analysis_job_id = active_project_id
            st.session_state["analysis_job_id"] = active_project_id
    job_snapshot = analysis_job_snapshot(analysis_job_id)
    job_active = bool(job_snapshot and job_snapshot["status"] in {
        "queued", "running", "stopping",
    })

    if active_project_id and resumable_run(current_project, active_project_id):
        checkpoint_rows = resumable_rows(current_project, active_project_id)
        suffix = (f": готово {checkpoint_rows} строк"
                  if checkpoint_rows else "")
        st.info(
            "Найден совместимый незавершённый запуск"
            f"{suffix}. После запуска анализ продолжится с первой необработанной строки."
        )

    local_col, save_col, run_col = st.columns(3)
    with local_col:
        if st.button("Сохранить проект локально", width="stretch",
                     disabled=job_active):
            try:
                project = build_project()
                last_result = st.session_state.get("last_result")
                result_to_save = last_result if same_analysis(st.session_state.get("last_project"), project) else None
                project_id = save_project(project, result_to_save,
                                          project_id=st.session_state.get("project_id"))
                if isinstance(project.data, Path) and str(project.data) != local_csv.strip():
                    st.session_state["pending_local_source"] = {
                        "revision": rev, "path": str(project.data),
                    }
                st.session_state["project_id"] = project_id
                st.session_state["draft"] = project
                st.session_state["last_result"] = result_to_save
                st.session_state["last_project"] = project if result_to_save else None
                if result_to_save is None:
                    st.session_state["result_archive"] = None
                st.session_state["project_notice"] = "Проект сохранён в папке projects/."
                st.session_state["workspace_state"] = "saved"
                st.session_state["seed_autosave_fingerprint"] = True
                st.session_state["active_tab"] = TAB_NAMES[3]
                st.rerun()
            except Exception as exc:
                st.error(f"Не удалось сохранить проект: {exc}")
    with save_col:
        if st.button("Подготовить ZIP проекта", width="stretch",
                     disabled=isinstance(data, Path) or job_active):
            try:
                project = build_project()
                st.session_state["project_archive"] = (
                    bundle_filename(project.name), export_project(project), project)
                st.success("Архив подготовлен. Скачайте его ниже.")
            except Exception as exc:
                st.error(f"Проверьте настройки проекта: {exc}")
    with run_col:
        if st.button("Запустить анализ", type="primary", width="stretch",
                     disabled=job_active,
                     on_click=keep_tab, args=(TAB_NAMES[3],)):
            try:
                project = build_project()
                analysis_project = copy.deepcopy(project)
                analysis_project.model.input.ground_truth = {}
                analysis_project.judge.enabled = False
                previous_result = st.session_state.get("last_result")
                previous_project = st.session_state.get("last_project")
                extendable_result = (previous_result if same_analysis_except_limit(
                    previous_project, project) else None)
                project_id = st.session_state.get("project_id")
                if not project_id:
                    project_id = save_project(project)
                    st.session_state["project_id"] = project_id
                resume_path = run_workspace(project_id)
                run_overview = cached_input_overview(
                    data, filename, sheet, file_signature(data))
                total_rows = run_overview["rows"]
                planned = (
                    int(limit)
                    if int(limit) and not run_overview.get("rows_exact", True)
                    else min(total_rows, int(limit)) if int(limit) else total_rows
                )
                source_path = local_csv.strip().strip('"')

                background_analysis = make_analysis_worker(
                    project=project,
                    analysis_project=analysis_project,
                    api_key=api_key,
                    project_id=project_id,
                    resume_path=resume_path,
                    previous_project=previous_project if extendable_result else None,
                    previous_result=extendable_result,
                    source_path=source_path,
                )
                start_analysis_job(project_id, background_analysis, planned)
                st.session_state["analysis_job_id"] = project_id
                st.session_state["active_tab"] = TAB_NAMES[3]
                st.rerun()
            except ValueError as exc:
                st.error(f"Проверьте настройки проекта: {exc}")
            except Exception as exc:
                st.error(connection_error_message(exc) or
                         f"Не удалось запустить анализ: {type(exc).__name__}: {exc}")

    monitor_job_id = st.session_state.get("analysis_job_id")
    monitor_snapshot = analysis_job_snapshot(monitor_job_id)
    monitor_active = bool(monitor_snapshot and monitor_snapshot["status"] in {
        "queued", "running", "stopping",
    })

    @st.fragment(run_every=0.5 if monitor_active else None)
    def analysis_monitor():
        job_id = st.session_state.get("analysis_job_id")
        snapshot = analysis_job_snapshot(job_id)
        if snapshot is None:
            return
        status = snapshot["status"]
        done = int(snapshot["completed"])
        total = max(int(snapshot["total"]), 1)
        if status in {"queued", "running", "stopping"}:
            label = (f"Анализ: {done} из {total} строк"
                     if status != "stopping"
                     else f"Останавливаем после текущих запросов: готово {done} из {total}")
            st.progress(min(done / total, 1.0), text=label)
            if status == "stopping":
                st.info("Новые запросы не запускаются. Ожидаем завершения уже отправленных запросов.")
            if st.button("Остановить анализ", type="primary", width="stretch",
                         disabled=status == "stopping", key="stop_analysis_job"):
                request_analysis_stop(job_id)
                st.rerun(scope="fragment")
            return

        if status == "completed":
            payload = analysis_job_result(job_id)
            if payload is None:
                st.error("Анализ завершился без результата.")
                return
            project = payload["project"]
            result = payload["result"]
            st.session_state["last_result"] = result
            st.session_state["last_project"] = project
            st.session_state["project_id"] = payload["project_id"]
            st.session_state["result_archive"] = (
                bundle_filename(project.name), export_project(project, result)
            ) if not isinstance(project.data, Path) and not result.output_path else None
            if (isinstance(project.data, Path)
                    and str(project.data) != payload["source_path"]):
                st.session_state["pending_local_source"] = {
                    "revision": rev, "path": str(project.data),
                }
            st.session_state["workspace_state"] = "saved"
            st.session_state["seed_autosave_fingerprint"] = True
            st.session_state["project_notice"] = (
                f"Анализ завершён: обработано {result.costs.get('rows', 0)} строк. "
                "Результат сохранён локально."
            )
            if payload["save_warning"]:
                st.session_state["project_warning"] = payload["save_warning"]
            st.session_state["active_tab"] = TAB_NAMES[3]
            st.session_state["analysis_job_id"] = None
            forget_analysis_job(job_id)
            st.rerun()

        if status == "stopped":
            ready = resumable_rows(current_project, job_id)
            st.session_state["project_notice"] = (
                f"Анализ остановлен. Сохранено готовых строк: {ready}. "
                "Нажмите «Запустить анализ», чтобы продолжить."
            )
            st.session_state["active_tab"] = TAB_NAMES[3]
            st.session_state["analysis_job_id"] = None
            forget_analysis_job(job_id)
            st.rerun()

        if status == "failed":
            error = analysis_job_error(job_id)
            safe_message = connection_error_message(error) if error else None
            if not safe_message:
                detail = (f"{snapshot['error_type']}: {snapshot['error_message']}"
                          if snapshot["error_type"] else "неизвестная ошибка")
                secret = str(st.session_state.get("api_key", "") or "")
                if secret:
                    detail = detail.replace(secret, "[REDACTED]")
                safe_message = f"Анализ не завершился: {detail}"
            st.session_state["project_warning"] = safe_message
            st.session_state["active_tab"] = TAB_NAMES[3]
            st.session_state["analysis_job_id"] = None
            forget_analysis_job(job_id)
            st.rerun()

    analysis_monitor()

    project_archive = st.session_state.get("project_archive")
    if project_archive and current_project == project_archive[2]:
        st.download_button("Скачать проект без результатов", data=project_archive[1],
                           file_name=project_archive[0], mime="application/zip")
    elif project_archive:
        st.warning("После изменений подготовьте ZIP заново: прежний архив содержит старые настройки.")

    result = st.session_state.get("last_result")
    if result is not None:
        st.header("Результат")
        result_is_current = same_analysis(current_project, st.session_state.get("last_project"))
        result_project = st.session_state.get("last_project")
        result_filename = result.source_filename or (result_project.filename if result_project else "неизвестный файл")
        result_time = format_local_time(result.completed_at) if result.completed_at else "время запуска не сохранено"
        st.caption(f"Источник: {result_filename} · завершён: {result_time}")
        if not result_is_current:
            st.warning(f"Этот результат относится к файлу «{result_filename}» и предыдущей версии настроек. "
                       f"Сейчас активен файл «{filename}». Для него запустите анализ снова.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Строк", result.costs.get("rows", 0))
        c2.metric("Успешно", result.costs.get("ok", 0))
        c3.metric("Ошибок", result.costs.get("errors", 0))
        c4.metric("Токенов", result.costs.get("total_tokens", 0))
        st.dataframe(result.preview, hide_index=True, width="stretch")
        result_pricing = result_project.model.pricing if result_project else None
        cost_text = (f"Стоимость по настройкам: ${result.costs.get('cost_usd', 0):.4f}"
                     if result_pricing and (result_pricing.input_per_1k > 0 or
                                            result_pricing.output_per_1k > 0)
                     else "Стоимость не рассчитана")
        st.caption(f"{cost_text} · Среднее время ответа: {result.costs.get('avg_latency_s', 0):.2f} с")
        if result.costs.get("errors", 0):
            try:
                failed = result_frame(result, nrows=5_000 if result.output_path else None)
                failed = failed[failed["_status"].fillna("error") != "ok"]
                st.error(f"Строк с ошибками: {result.costs['errors']}. Подробности в колонке _error.")
                st.dataframe(failed, hide_index=True, width="stretch")
                if result.output_path:
                    st.caption("Для большого CSV показаны ошибки первых 5 000 строк. Полный результат сохранён на диске.")
                if result_is_current and st.button(
                        "Повторить только строки с ошибками", type="primary",
                        on_click=keep_tab, args=(TAB_NAMES[3],)):
                    with st.spinner("Повторная обработка ошибочных строк..."):
                        updated = retry_failed_rows(current_project, result, api_key=api_key)
                    st.session_state["last_result"] = updated
                    st.session_state["result_archive"] = (
                        bundle_filename(current_project.name), export_project(current_project, updated))
                    st.session_state["project_id"] = save_project(
                        current_project, updated, project_id=st.session_state.get("project_id"))
                    st.session_state["active_tab"] = TAB_NAMES[3]
                    st.rerun()
            except Exception as exc:
                st.warning(f"Не удалось показать ошибки или повторить строки: {exc}")
        if result.mode == "chunk":
            st.info("Результат сохранён в CSV. Судью и метрики можно запустить на отдельных вкладках.")
        if result.output_path:
            st.success(f"Полная таблица результата сохранена: {result.output_path}")
            st.caption("Для большого CSV откройте или скопируйте этот файл с диска.")
        else:
            st.download_button("Скачать таблицу результатов", data=result.output_bytes,
                               file_name=result.output_name,
                               mime="text/csv" if result.output_name.endswith(".csv") else
                                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        result_archive = st.session_state.get("result_archive")
        if result_archive:
            st.download_button("Скачать весь проект с результатами", data=result_archive[1],
                               file_name=result_archive[0], mime="application/zip")

    project_id = st.session_state.get("project_id")
    if project_id:
        runs = list_runs(project_id)
        if runs:
            with st.expander(f"История запусков ({len(runs)})"):
                selected_run = st.selectbox("Запуск", runs,
                                            format_func=lambda run: f"{run['saved_at'][:19]} · "
                                            f"{run['rows']} строк · {run['mode']}",
                                            key=f"history_{project_id}")
                if st.button("Показать выбранный запуск"):
                    try:
                        archived_project, archived_result = load_run(project_id, selected_run["id"])
                        st.session_state["last_project"] = archived_project
                        st.session_state["last_result"] = archived_result
                        st.session_state["result_archive"] = (
                            bundle_filename(archived_project.name), export_project(archived_project, archived_result))
                        st.session_state["active_tab"] = TAB_NAMES[3]
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Не удалось открыть запуск: {exc}")
