"""Чтение входных данных и сохранение результатов (§1, §4)."""
from __future__ import annotations

from pathlib import Path
import codecs
import csv

import pandas as pd

from .config import ModelConfig, OutputConfig


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def csv_read_options(path) -> dict:
    """Detect the delimiter and supported encoding from a bounded byte sample."""
    with Path(path).open("rb") as source:
        raw = source.read(8192)
    try:
        codecs.getincrementaldecoder("utf-8-sig")().decode(raw, final=False)
        encoding = "utf-8-sig"
    except UnicodeDecodeError:
        encoding = "cp1251"
    sample = raw.decode(encoding, errors="replace")
    try:
        separator = csv.Sniffer().sniff(sample, delimiters=",;\t").delimiter
    except csv.Error:
        separator = ","
    return {"sep": separator, "encoding": encoding}


def prepare_ids(df: pd.DataFrame, id_field) -> pd.DataFrame:
    """Добавляет служебную колонку _id (ключ для джойна и чекпойнта)."""
    df = df.copy()
    if id_field == "auto":
        df["_id"] = df.index.astype(str)
    elif isinstance(id_field, list):
        df["_id"] = df[id_field].astype(str).agg("||".join, axis=1)
    else:
        if id_field not in df.columns:
            raise ValueError(f"id_field '{id_field}' нет в файле. Колонки: {list(df.columns)}")
        df["_id"] = df[id_field].astype(str)
    dups = int(df["_id"].duplicated().sum())
    if dups:
        print(f"[!] В ключе {dups} дублей — джойн может размножить строки. Проверь id_field.")
    return df


def read_input(model_cfg: ModelConfig) -> pd.DataFrame:
    ic = model_cfg.input
    p = str(ic.file).lower()
    if p.endswith((".xlsx", ".xls")):
        df = pd.read_excel(ic.file, sheet_name=ic.sheet)
    else:
        df = pd.read_csv(ic.file, **csv_read_options(ic.file))
    if ic.limit and ic.limit > 0:
        df = df.head(ic.limit)
    # частая ловушка: в xlsx ячейка, начинающаяся с '=', читается как формула → NaN
    for f in ic.input_fields:
        if f in df.columns and df[f].isna().all():
            print(f"[!] Входная колонка '{f}' полностью пустая (все NaN). "
                  "Если вход — xlsx и текст начинается с '=', Excel принял его за формулу. "
                  "Сохрани файл как CSV или убедись, что ячейки не начинаются с '='.")
    return prepare_ids(df, ic.id_field)


def preview_input(model_cfg: ModelConfig, n: int = 5) -> pd.DataFrame:
    """Лёгкое превью входа (первые n строк) без загрузки всего файла.

    Для §1/§2 тетрадки и чанк-режима, где весь файл (до 1М строк) грузить нельзя.
    """
    ic = model_cfg.input
    p = str(ic.file).lower()
    if p.endswith((".xlsx", ".xls")):
        df = pd.read_excel(ic.file, sheet_name=ic.sheet, nrows=n)
    else:
        df = pd.read_csv(ic.file, nrows=n, **csv_read_options(ic.file))
    return prepare_ids(df, ic.id_field)


def build_merged(original_df, results_df, judge_df=None) -> pd.DataFrame:
    """Исходник + результаты (+ судья) по ключу _id — готовый файл для выгрузки и метрик."""
    merged = original_df.merge(results_df, on="_id", how="left", suffixes=("", "_res"))
    if judge_df is not None and len(judge_df):
        merged = merged.merge(judge_df, on="_id", how="left", suffixes=("", "_judge"))
    return merged


def _write_xlsx_safe(df: pd.DataFrame, path: str, sheet_name: str = "results"):
    """Пишет xlsx и чинит ячейки, которые openpyxl принял за формулы.

    Текст, начинающийся с '=' (напр. '=== Диалог N ==='), openpyxl сохраняет как
    формулу и при повторном чтении он теряется. Помечаем такие ячейки как строки.
    """
    from openpyxl import load_workbook
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        df.to_excel(xl, sheet_name=sheet_name, index=False)
    wb = load_workbook(path)
    changed = False
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                if c.data_type == "f" and isinstance(c.value, str):
                    c.data_type = "s"
                    changed = True
    if changed:
        wb.save(path)


def save_results(merged: pd.DataFrame, output_cfg: OutputConfig) -> str:
    ensure_dir(output_cfg.dir)
    path = str(Path(output_cfg.dir) / output_cfg.results_file)
    if path.lower().endswith(".csv"):
        merged.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        _write_xlsx_safe(merged, path)
    return path


# ============================================================
#  Потоковый чанк-режим (большие CSV, §3 для 1М строк)
# ============================================================

def iter_input_chunks(model_cfg: ModelConfig):
    """Генератор (chunk_index, DataFrame) с готовым _id. Память — один чанк за раз."""
    ic = model_cfg.input
    if str(ic.file).lower().endswith((".xlsx", ".xls")):
        raise ValueError("Чанк-режим поддерживает только CSV (xlsx не держит 1М строк). "
                         "Сохрани вход как CSV.")
    limit = ic.limit if ic.limit and ic.limit > 0 else None
    read, offset = 0, 0
    for i, chunk in enumerate(pd.read_csv(
            ic.file, chunksize=model_cfg.chunk_size, **csv_read_options(ic.file))):
        if limit is not None:
            if read >= limit:
                break
            if read + len(chunk) > limit:
                chunk = chunk.iloc[: limit - read]
        read += len(chunk)
        # глобальный сквозной индекс — чтобы id_field: auto не пересекался между чанками
        chunk.index = range(offset, offset + len(chunk))
        offset += len(chunk)
        yield i, prepare_ids(chunk, ic.id_field)


def output_columns(sample_chunk: pd.DataFrame, prompt_cfg, n_samples: int) -> list[str]:
    """Фиксированный порядок колонок выходного CSV (чтобы строки не «рвались» между чанками)."""
    orig = list(sample_chunk.columns)
    out_fields = [c.name for c in prompt_cfg.columns]
    conf = [f"{c.name}_conf" for c in prompt_cfg.llm_columns] if n_samples > 1 else []
    meta = ["_status", "_error", "_retries", "_samples", "_confidence", "_pack_size",
            "_prompt_tokens", "_completion_tokens", "_total_tokens", "_cost", "_latency_s"]
    return list(dict.fromkeys(orig + out_fields + conf + meta))


def append_csv(chunk_df: pd.DataFrame, path: str, columns: list[str], write_header: bool):
    """Дописать чанк в выходной CSV с фиксированным набором колонок."""
    chunk_df.reindex(columns=columns).to_csv(
        path, mode="a", header=write_header, index=False, encoding="utf-8-sig")
