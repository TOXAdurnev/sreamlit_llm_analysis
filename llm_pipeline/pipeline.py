"""Единая точка входа: режим прогона выбирается из конфига (chunk_size, pack_size).

Матрица режимов (оба ключа в `model.yaml`, 0 = выключено):

| chunk_size | pack_size | режим                                                      |
|-----------:|----------:|------------------------------------------------------------|
|          0 |       0/1 | **обычный**: весь файл в память, 1 строка = 1 запрос        |
|          0 |      N>1  | весь файл, но по N строк в одном запросе (батчи / pack)     |
|        M>0 |       0/1 | потоковый чанк-режим по M строк, 1 строка = 1 запрос        |
|        M>0 |      N>1  | потоковый чанк-режим + батчи внутри чанка                  |

`pack_size` работает внутри любого режима (см. runner.process_items);
`chunk_size` выбирает потоковый чанк-режим против «весь файл».
Ничего не указал — оба 0 → обычный режим.
"""
from __future__ import annotations

from . import io_utils
from .runner import PipelineRunner
from .stream import run_streaming


def run_pipeline(model_cfg, prompt_cfg, progress=None, cancelled=None) -> dict:
    """Прогон профиля с авто-выбором режима из конфига.

    Возвращает dict:
      - mode: "chunk" | "full"
      - output: путь к результату
      - summary: сводка (строки/ok/ошибки/токены)
      - df/input_df/results_df: DataFrame'ы (только в режиме "full"; в "chunk" — None,
        результат лежит только в выходном CSV, судья/метрики гони отдельно на выборке).
    """
    if model_cfg.chunked:
        print(f"[режим] чанк-стриминг: chunk_size={model_cfg.chunk_size}, "
              f"pack_size={model_cfg.effective_pack_size}")
        summary = run_streaming(model_cfg, prompt_cfg, progress=progress, cancelled=cancelled)
        return {"mode": "chunk", "output": summary["output"], "summary": summary,
                "df": None, "input_df": None, "results_df": None}

    ps = model_cfg.effective_pack_size
    print(f"[режим] весь файл: pack_size={ps}"
          + (" (батчи)" if ps > 1 else " (1 строка = 1 запрос)"))
    df = io_utils.read_input(model_cfg)
    runner = PipelineRunner(model_cfg, prompt_cfg, progress=progress, cancelled=cancelled)
    results = runner.run(df)
    merged = io_utils.build_merged(df, results)
    path = io_utils.save_results(merged, model_cfg.output)

    ok = int((results["_status"] == "ok").sum()) if "_status" in results.columns else len(results)
    tokens = int(results["_total_tokens"].fillna(0).sum()) if "_total_tokens" in results.columns else 0
    summary = {"rows": len(df), "ok": ok, "errors": len(df) - ok, "tokens": tokens, "output": path}
    print(f"ГОТОВО (весь файл): строк {len(df)} | ok {ok} | ошибок {len(df) - ok} "
          f"| токенов {tokens} -> {path}")
    return {"mode": "full", "output": path, "summary": summary,
            "df": merged, "input_df": df, "results_df": results}
