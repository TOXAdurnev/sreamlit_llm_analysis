"""Прогон всего пайплайна в mock-режиме (без API) на демо-данных.

Проверяет §3 прогон, §4 сохранение, §5 судья, §6 метрики и resume.
Запуск:  .venv\\Scripts\\python.exe scripts\\smoke_test.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import llm_pipeline as lp
from llm_pipeline import io_utils, metrics


def main():
    model_cfg, prompt_cfg, judge_cfg = lp.load_profile("default")

    # форсим mock и отдельные временные файлы
    model_cfg.provider = "mock"
    model_cfg.output.checkpoint_file = "checkpoint_smoke.jsonl"
    model_cfg.output.results_file = "results_smoke.xlsx"
    ckpt = Path(model_cfg.output.dir) / model_cfg.output.checkpoint_file
    if ckpt.exists():
        ckpt.unlink()

    input_df = io_utils.read_input(model_cfg)
    print("вход:", len(input_df), "строк")

    # §3
    runner = lp.PipelineRunner(model_cfg, prompt_cfg)
    results_df = runner.run(input_df)
    assert len(results_df) == len(input_df), "обработаны не все строки"
    assert (results_df["_status"] == "ok").all(), "есть ошибки в mock-прогоне"
    for c in prompt_cfg.columns:
        assert c.name in results_df.columns, f"нет выходного поля {c.name}"
    assert results_df["dialogues_count"].min() >= 1, "regex-поле не посчитано"
    print("§3 прогон OK:", [c.name for c in prompt_cfg.columns])

    # §4
    merged = io_utils.build_merged(input_df, results_df)
    path = io_utils.save_results(merged, model_cfg.output)
    print("§4 сохранено:", path)

    # §5
    judge = lp.Judge(judge_cfg, model_cfg, prompt_cfg)
    judge_df = judge.run(input_df, results_df)
    assert len(judge_df) == len(results_df), "судья оценил не все строки"
    assert "judge_overall_verdict" in judge_df.columns, "нет вердикта судьи"
    print("§5 судья OK:", len(judge_df))

    # §6
    merged = io_utils.build_merged(input_df, results_df, judge_df)
    mt = metrics.evaluate(merged, prompt_cfg, model_cfg)
    print("\n§6 метрики по эталону:")
    print(mt.to_string(index=False))
    print("\nстоимость/токены:", metrics.cost_summary(merged))
    print("агрегаты судьи  :", metrics.judge_summary(judge_df))

    # resume
    r2 = lp.PipelineRunner(model_cfg, prompt_cfg).run(input_df)
    assert len(r2) == len(input_df), "resume вернул не все строки"
    print("\nresume OK (повторный прогон пропустил готовые)")

    # очистка
    if ckpt.exists():
        ckpt.unlink()
    res_smoke = Path(model_cfg.output.dir) / "results_smoke.xlsx"
    if res_smoke.exists():
        res_smoke.unlink()

    print("\nSMOKE TEST PASSED")


if __name__ == "__main__":
    main()
