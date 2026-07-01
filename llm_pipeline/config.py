"""Загрузка и валидация YAML-конфигов (§1 модель/вход, §2 промпт, §5 судья)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


# ============================================================
#  §1. Модель + входные данные
# ============================================================

class InputConfig(BaseModel):
    file: str
    sheet: int | str = 0
    id_field: str | list[str] = "id"
    input_fields: list[str] = Field(default_factory=list)
    limit: int = 0
    ground_truth: dict[str, str] = Field(default_factory=dict)


class OutputConfig(BaseModel):
    dir: str = "data/output"
    results_file: str = "results.xlsx"
    checkpoint_file: str = "checkpoint.jsonl"
    resume: bool = True


class Pricing(BaseModel):
    input_per_1k: float = 0.0
    output_per_1k: float = 0.0


class ModelConfig(BaseModel):
    provider: Literal["openai", "mock"] = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 1024
    n_samples: int = 1                # >1 = self-consistency: N сэмплов на строку + голосование
    sample_temperature: float = 0.7   # температура сэмплов при n_samples>1 (нужен разброс)
    chunk_size: int = 0               # >0 = потоковый чанк-режим (для больших CSV); 0 = весь файл
    pack_size: int = 0                # >1 = N строк в одном запросе (батчи; фолбэк на 1); 0/1 = по одной
    workers: int = 8
    max_retries: int = 4
    timeout: float = 60.0
    backoff_base: float = 2.0
    rate_limit_rpm: int = 0
    preflight: bool = True   # быстрая проверка связи перед прогоном (быстрый фейл вместо зависания)
    structured_output: Literal["json_schema", "json_object"] = "json_schema"
    input: InputConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    pricing: Pricing = Field(default_factory=Pricing)

    # подтягиваются из .env
    api_key: str | None = None
    base_url: str | None = None

    def resolve_env(self) -> "ModelConfig":
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.base_url = os.getenv("OPENAI_BASE_URL")
        # быстрый override провайдера без правки YAML: LLM_PROVIDER=mock|openai
        if os.getenv("LLM_PROVIDER"):
            self.provider = os.getenv("LLM_PROVIDER")
        return self

    # ----- режимы прогона (0 = выключено) -----
    @property
    def chunked(self) -> bool:
        """chunk_size > 0 → потоковый чанк-режим; иначе весь файл в память."""
        return self.chunk_size > 0

    @property
    def effective_pack_size(self) -> int:
        """Сколько строк слать за запрос: 0/1 → по одной, N>1 → батч (pack)."""
        return max(1, self.pack_size)

    @model_validator(mode="after")
    def _validate_modes(self):
        if self.chunk_size < 0:
            raise ValueError("chunk_size не может быть отрицательным (0 = весь файл, >0 = чанки)")
        if self.pack_size < 0:
            raise ValueError("pack_size не может быть отрицательным (0/1 = по одной строке, >1 = батч)")
        if self.chunked and not str(self.output.results_file).lower().endswith(".csv"):
            raise ValueError(
                "chunk_size > 0 (чанк-режим) требует output.results_file с расширением .csv "
                "(xlsx не держит большие файлы). Укажи results_file: results.csv")
        return self


# ============================================================
#  §2. Промпт + столбцы
# ============================================================

ColumnType = Literal["text", "category", "bool", "number"]


class ColumnSpec(BaseModel):
    name: str
    type: ColumnType
    prompt: str = ""
    options: list[str] | None = None
    options_file: str | None = None           # подгрузить options (enum) из файла-справочника
    options_sheet: str | int = 0
    options_column: str | None = None
    range: list[float] | None = None
    inputs: list[str] | None = None           # свой набор входов для столбца
    source: Literal["llm", "regex"] = "llm"    # regex = детерминированный подсчёт
    pattern: str | None = None

    @field_validator("range")
    @classmethod
    def _range_len(cls, v):
        if v is not None and len(v) != 2:
            raise ValueError("range должен быть [min, max]")
        return v

    @model_validator(mode="after")
    def _consistency(self):
        if self.type == "category" and not self.options and not self.options_file:
            raise ValueError(f"столбец '{self.name}': type=category требует options или options_file")
        if self.options_file and not self.options_column:
            raise ValueError(f"столбец '{self.name}': options_file требует options_column")
        if self.source == "regex" and not self.pattern:
            raise ValueError(f"столбец '{self.name}': source=regex требует pattern")
        return self

    @property
    def is_integer(self) -> bool:
        """number с целыми границами трактуем как integer."""
        if self.type != "number" or not self.range:
            return False
        return all(float(x).is_integer() for x in self.range)


class FewShotExample(BaseModel):
    inputs: dict[str, str] = Field(default_factory=dict)   # значения входных полей
    outputs: dict = Field(default_factory=dict)            # ожидаемые значения выходных полей


class PromptConfig(BaseModel):
    header: str
    columns: list[ColumnSpec]
    examples: list[FewShotExample] = Field(default_factory=list)

    @property
    def llm_columns(self) -> list[ColumnSpec]:
        return [c for c in self.columns if c.source == "llm"]

    @property
    def regex_columns(self) -> list[ColumnSpec]:
        return [c for c in self.columns if c.source == "regex"]


# ============================================================
#  §5. Судья
# ============================================================

class Criterion(BaseModel):
    name: str
    prompt: str


class JudgeConfig(BaseModel):
    enabled: bool = True
    model: str = "gpt-4o"
    temperature: float = 0.0
    max_tokens: int = 1024
    comments: bool = True   # писать текстовые обоснования; False = быстрый режим (только баллы)
    criteria: list[Criterion] = Field(default_factory=list)
    verdict_prompt: str = "Дай общий вердикт."
    verdict_options: list[str] = Field(default_factory=lambda: ["хорошо", "сомнительно", "плохо"])
    # как выносить вердикт: model (суждение модели) | from_scores (детерминированно из баллов criteria)
    verdict_mode: Literal["model", "from_scores"] = "model"
    verdict_agg: Literal["mean", "min"] = "mean"          # как сворачивать баллы criteria
    verdict_thresholds: list[float] | None = None          # убыв. пороги длиной len(options)-1


# ============================================================
#  Загрузка
# ============================================================

def _load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_config(path="configs/default/model.yaml") -> ModelConfig:
    return ModelConfig(**_load_yaml(path)).resolve_env()


def _resolve_option_files(pc: PromptConfig) -> PromptConfig:
    """Подгрузить options (enum) из файла-справочника для столбцов с options_file."""
    import pandas as pd
    for c in pc.columns:
        if c.options_file and not c.options:
            p = str(c.options_file)
            if p.lower().endswith((".xlsx", ".xls")):
                df = pd.read_excel(c.options_file, sheet_name=c.options_sheet)
            else:
                df = pd.read_csv(c.options_file)
            vals = df[c.options_column].dropna().astype(str).str.strip()
            c.options = list(dict.fromkeys(vals))  # уникальные, порядок сохранён
    return pc


def load_prompt_config(path="configs/default/prompt.yaml") -> PromptConfig:
    return _resolve_option_files(PromptConfig(**_load_yaml(path)))


def load_judge_config(path="configs/default/judge.yaml") -> JudgeConfig:
    return JudgeConfig(**_load_yaml(path))


def load_configs(configs_dir="configs/default"):
    d = Path(configs_dir)
    return (
        load_model_config(d / "model.yaml"),
        load_prompt_config(d / "prompt.yaml"),
        load_judge_config(d / "judge.yaml"),
    )


def load_profile(name="default", configs_base="configs", output_base="data/output"):
    """Загрузить профиль configs/<name>/ и направить выход в data/output/<name>/.

    Профиль = полный набор model.yaml/prompt.yaml/judge.yaml. Для нового —
    скопируй папку: configs/default → configs/<name> и поменяй промпты.
    """
    cdir = Path(configs_base) / name
    if not cdir.exists():
        raise FileNotFoundError(f"профиль '{name}' не найден: нет папки {cdir}")
    mc, pc, jc = load_configs(cdir)
    mc.output.dir = str(Path(output_base) / name)  # выход с namespace по профилю
    return mc, pc, jc
