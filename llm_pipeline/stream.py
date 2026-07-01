"""Потоковый чанк-режим для больших CSV (1М строк): память под контролем + resume.

Читаем CSV порциями, каждый чанк прогоняем существующей машинерией (_process_row +
parallel_map + чекпойнт), собираем merged по чанку и ДОПИСЫВАЕМ в выходной CSV.
Resume — по прогресс-маркеру (готовые чанки пропускаются) + чекпойнту (LLM не зовём повторно).
"""
from __future__ import annotations

import json
from pathlib import Path

from . import io_utils
from .runner import PipelineRunner


def _progress_path(output_cfg) -> Path:
    stem = Path(output_cfg.results_file).stem
    return Path(output_cfg.dir) / f"{stem}.progress.json"


def _load_progress(p: Path) -> dict:
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"chunks_done": 0, "rows_written": 0}


def _save_progress(p: Path, chunks_done: int, rows_written: int):
    p.write_text(json.dumps({"chunks_done": chunks_done, "rows_written": rows_written}),
                 encoding="utf-8")


def run_streaming(model_cfg, prompt_cfg) -> dict:
    """Потоковый прогон профиля над большим CSV. Возвращает сводку (не DataFrame)."""
    import pandas as pd

    out = model_cfg.output
    if not str(out.results_file).lower().endswith(".csv"):
        raise ValueError("Чанк-режим пишет только CSV. Укажи output.results_file: results.csv")
    if model_cfg.chunk_size <= 0:
        raise ValueError("chunk_size должен быть > 0 для чанк-режима")

    io_utils.ensure_dir(out.dir)
    out_path = str(Path(out.dir) / out.results_file)
    prog_path = _progress_path(out)
    prog = _load_progress(prog_path)
    chunks_done, rows_written = prog["chunks_done"], prog["rows_written"]

    runner = PipelineRunner(model_cfg, prompt_cfg)

    # resume: множество уже посчитанных id (ok) — одноразовый скан чекпойнта
    done_ids: set[str] = set()
    if chunks_done > 0:
        for rec in runner._iter_ckpt():
            if rec.get("_status") == "ok":
                done_ids.add(str(rec.get("_id")))
        print(f"[resume] пропускаю {chunks_done} готовых чанков; посчитано строк: {len(done_ids)}")

    columns = None
    preflighted = False
    totals = {"rows": 0, "ok": 0, "err": 0, "tokens": 0, "cost": 0.0}

    for idx, chunk in io_utils.iter_input_chunks(model_cfg):
        if idx < chunks_done:
            continue  # чанк уже записан в прошлом прогоне

        if columns is None:
            columns = io_utils.output_columns(chunk, prompt_cfg, model_cfg.n_samples)

        chunk_ids = [str(x) for x in chunk["_id"].tolist()]
        rows = {cid: chunk.iloc[i].to_dict() for i, cid in enumerate(chunk_ids)}
        items = [(cid, rows[cid]) for cid in chunk_ids if cid not in done_ids]

        recs = []
        if items:
            if not preflighted:
                runner._preflight()
                preflighted = True
            recs = runner.process_items(items, desc=f"чанк {idx}")

        # собрать recs всего чанка: новые + (при resume) ранее посчитанные из чекпойнта
        rec_by_id = {r["_id"]: r for r in recs}
        need = {cid for cid in chunk_ids if cid not in rec_by_id}
        if need:
            for rec in runner._iter_ckpt():
                rid = str(rec.get("_id"))
                if rid in need:
                    rec_by_id[rid] = rec
                    need.discard(rid)
                    if not need:
                        break

        results_df = pd.DataFrame(
            [rec_by_id.get(cid, {"_id": cid, "_status": "error", "_error": "нет записи"})
             for cid in chunk_ids])
        merged = io_utils.build_merged(chunk, results_df)

        # атомарно: сначала дописываем весь чанк, потом сдвигаем прогресс
        io_utils.append_csv(merged, out_path, columns, write_header=(rows_written == 0))
        rows_written += len(chunk)
        _save_progress(prog_path, idx + 1, rows_written)

        st = results_df.get("_status")
        ok = int((st == "ok").sum()) if st is not None else 0
        totals["rows"] += len(chunk)
        totals["ok"] += ok
        totals["err"] += len(chunk) - ok
        for col, key in (("_total_tokens", "tokens"), ("_cost", "cost")):
            if col in results_df.columns:
                totals[key] += float(pd.to_numeric(results_df[col], errors="coerce").fillna(0).sum())
        print(f"  чанк {idx}: строк {len(chunk)} | всего {totals['rows']} "
              f"| ok {totals['ok']} | ошибок {totals['err']} | токенов {int(totals['tokens'])}")

    summary = {"rows": totals["rows"], "ok": totals["ok"], "errors": totals["err"],
               "tokens": int(totals["tokens"]), "cost": round(totals["cost"], 4), "output": out_path}
    print(f"\nГОТОВО: строк {summary['rows']} | ok {summary['ok']} | ошибок {summary['errors']} "
          f"| токенов {summary['tokens']} | стоимость ${summary['cost']} -> {out_path}")
    return summary


def estimate(model_cfg, prompt_cfg, sample_rows: int = 20) -> dict:
    """Оценка токенов/стоимости на маленькой выборке × число строк (dry-run перед 1М)."""
    import pandas as pd

    # работаем на копии — не мутируем конфиг вызывающего (иначе оценочный checkpoint утечёт в прогон)
    model_cfg = model_cfg.model_copy(deep=True)

    with open(model_cfg.input.file, encoding="utf-8") as f:
        total = max(sum(1 for _ in f) - 1, 0)

    df = io_utils.prepare_ids(pd.read_csv(model_cfg.input.file, nrows=sample_rows),
                              model_cfg.input.id_field)
    # временный чекпойнт, чтобы не пачкать основной
    model_cfg.output.checkpoint_file = "_estimate.ckpt.jsonl"
    model_cfg.output.resume = False
    ckpt = Path(model_cfg.output.dir) / model_cfg.output.checkpoint_file
    io_utils.ensure_dir(model_cfg.output.dir)
    if ckpt.exists():
        ckpt.unlink()

    runner = PipelineRunner(model_cfg, prompt_cfg)
    runner._preflight()
    recs = runner.process_items([(str(r["_id"]), r.to_dict()) for _, r in df.iterrows()], desc="оценка")
    rd = pd.DataFrame(recs)
    avg_tok = float(pd.to_numeric(rd["_total_tokens"], errors="coerce").mean())
    avg_cost = float(pd.to_numeric(rd["_cost"], errors="coerce").mean())
    if ckpt.exists():
        ckpt.unlink()

    print(f"строк в файле: {total}")
    print(f"средние токены/строку: {avg_tok:.0f}  ->  оценка всего: ~{avg_tok * total / 1e6:.1f}M токенов")
    if avg_cost > 0:
        print(f"оценка стоимости: ~${avg_cost * total:.2f} (при текущем pricing)")
    else:
        print("pricing не задан (0) — стоимость не оценить; задай pricing.* в model.yaml")
    return {"total_rows": total, "avg_tokens": round(avg_tok, 1),
            "est_cost": round(avg_cost * total, 2) if avg_cost > 0 else None}
