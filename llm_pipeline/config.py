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


# ============================================================
#  §2. Промпт + столбцы
# ============================================================

ColumnType = Literal["text", "category", "bool", "number"]


class ColumnSpec(BaseModel):
    name: str
    type: ColumnType
    prompt: str = ""
    options: list[str] | None = None
    range: list[float] | None = None
    inputs: list[str] | None = None          # свой набор входов для столбца
    source: Literal["llm", "regex"] = "llm"   # regex = детерминированный подсчёт
    pattern: str | None = None

    @field_validator("range")
    @classmethod
    def _range_len(cls, v):
        if v is not None and len(v) != 2:
            raise ValueError("range должен быть [min, max]")
        return v

    @model_validator(mode="after")
    def _consistency(self):
        if self.type == "category" and not self.options:
            raise ValueError(f"столбец '{self.name}': type=category требует options")
        if self.source == "regex" and not self.pattern:
            raise ValueError(f"столбец '{self.name}': source=regex требует pattern")
        return self

    @property
    def is_integer(self) -> bool:
        """number с целыми границами трактуем как integer."""
        if self.type != "number" or not self.range:
            return False
        return all(float(x).is_integer() for x in self.range)


class PromptConfig(BaseModel):
    header: str
    columns: list[ColumnSpec]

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
    criteria: list[Criterion] = Field(default_factory=list)
    verdict_prompt: str = "Дай общий вердикт."
    verdict_options: list[str] = Field(default_factory=lambda: ["хорошо", "сомнительно", "плохо"])


# ============================================================
#  Загрузка
# ============================================================

def _load_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_model_config(path="configs/model.yaml") -> ModelConfig:
    return ModelConfig(**_load_yaml(path)).resolve_env()


def load_prompt_config(path="configs/prompt.yaml") -> PromptConfig:
    return PromptConfig(**_load_yaml(path))


def load_judge_config(path="configs/judge.yaml") -> JudgeConfig:
    return JudgeConfig(**_load_yaml(path))


def load_configs(configs_dir="configs"):
    d = Path(configs_dir)
    return (
        load_model_config(d / "model.yaml"),
        load_prompt_config(d / "prompt.yaml"),
        load_judge_config(d / "judge.yaml"),
    )
