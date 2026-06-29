"""Журнал прогонов (eval-платформа): run_id + снимок конфига + метрики.

Каждый прогон пишется строкой в runs/runs.jsonl и отдельным runs/<run_id>.json.
compare_runs() сводит их в таблицу — видно, как версии промптов/моделей влияют на метрики.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from . import metrics
from .config import JudgeConfig, ModelConfig, PromptConfig


def _snapshot(mc: ModelConfig, pc: PromptConfig, jc: JudgeConfig | None) -> dict:
    return {
        "model": mc.model,
        "provider": mc.provider,
        "structured_output": mc.structured_output,
        "n_samples": mc.n_samples,
        "temperature": mc.temperature,
        "input_file": mc.input.file,
        "input_fields": list(mc.input.input_fields),
        "columns": [{"name": c.name, "type": c.type, "source": c.source} for c in pc.columns],
        "n_examples": len(pc.examples),
        "header": pc.header,
        "judge_mode": jc.verdict_mode if jc else None,
        "judge_criteria": [c.name for c in jc.criteria] if jc else [],
    }


def _config_hash(snapshot: dict) -> str:
    s = json.dumps(snapshot, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]


def _flat_metrics(mt: pd.DataFrame) -> dict:
    out = {}
    for _, r in mt.iterrows():
        f = r["field"]
        if pd.notna(r.get("accuracy")):
            out[f"acc_{f}"] = round(float(r["accuracy"]), 4)
        if pd.notna(r.get("MAE")):
            out[f"mae_{f}"] = round(float(r["MAE"]), 4)
        if pd.notna(r.get("fuzzy_mean")):
            out[f"fuzzy_{f}"] = round(float(r["fuzzy_mean"]), 4)
    return out


def log_run(model_cfg, prompt_cfg, judge_cfg, merged, judge_df=None,
            runs_dir="runs", notes="") -> tuple[str, dict]:
    runs = Path(runs_dir)
    runs.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # до миллисекунд
    snap = _snapshot(model_cfg, prompt_cfg, judge_cfg)

    cost = metrics.cost_summary(merged)
    mt = metrics.evaluate(merged, prompt_cfg, model_cfg)
    jsum = metrics.judge_summary(judge_df) if judge_df is not None else {}

    record = {
        "run_id": run_id,
        "profile": Path(model_cfg.output.dir).name,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config_hash": _config_hash(snap),
        "notes": notes,
        "model": snap["model"],
        "n_samples": snap["n_samples"],
        "n_examples": snap["n_examples"],
        "judge_mode": snap["judge_mode"],
        "rows": cost["rows"],
        "errors": cost["errors"],
        "tokens": cost["total_tokens"],
        "cost_usd": cost["cost_usd"],
        "avg_confidence": cost.get("avg_confidence"),
        **_flat_metrics(mt),
        "judge": jsum,
        "config": snap,
    }

    with open(runs / "runs.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    (runs / f"{run_id}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return run_id, record


def load_runs(runs_dir="runs") -> pd.DataFrame:
    p = Path(runs_dir) / "runs.jsonl"
    if not p.exists():
        return pd.DataFrame()
    rows = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def compare_runs(runs_dir="runs") -> pd.DataFrame:
    """Сводная таблица всех прогонов: ключевые параметры + метрики рядом."""
    df = load_runs(runs_dir)
    if df.empty:
        return df
    base = ["run_id", "profile", "timestamp", "model", "n_samples", "n_examples", "judge_mode",
            "config_hash", "rows", "errors", "tokens", "cost_usd", "avg_confidence", "notes"]
    metric_cols = sorted(c for c in df.columns if c.startswith(("acc_", "mae_", "fuzzy_")))
    keep = [c for c in base if c in df.columns] + metric_cols
    return df[keep]
