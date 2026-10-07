"""Потоковый чанк-режим для больших CSV (1М строк): память под контролем + resume.

Читаем CSV порциями, каждый чанк прогоняем существующей машинерией (_process_row +
parallel_map + чекпойнт), собираем merged по чанку и ДОПИСЫВАЕМ в выходной CSV.
Resume — по прогресс-маркеру (готовые чанки пропускаются) + чекпойнту (LLM не зовём повторно).
"""
from __future__ import annotations

import json
from pathlib import Path

from . import io_utils
from .runner import AnalysisCancelled, PipelineRunner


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


def _save_progress(p: Path, chunks_done: int, rows_written: int, totals: dict):
    """Persist enough state to resume with a correct cumulative summary."""
    payload = {"chunks_done": chunks_done, "rows_written": rows_written,
               "totals": totals}
    temporary = p.with_suffix(p.suffix + ".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(p)


def run_streaming(model_cfg, prompt_cfg, progress=None, cancelled=None) -> dict:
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

    completed = rows_written
    resumed_in_chunk = 0
    total = model_cfg.input.limit if model_cfg.input.limit > 0 else 0
    def on_chunk_progress(done, _total):
        if progress is not None:
            progress(completed + resumed_in_chunk + done, total)

    runner = PipelineRunner(model_cfg, prompt_cfg, progress=on_chunk_progress,
                            cancelled=cancelled)

    # resume: множество уже посчитанных id (ok) — одноразовый скан чекпойнта
    done_ids: set[str] = set()
    if runner._ckpt_path.exists():
        for rec in runner._iter_ckpt():
            if rec.get("_status") == "ok":
                done_ids.add(str(rec.get("_id")))
    if chunks_done or done_ids:
        print(f"[resume] пропускаю {chunks_done} готовых чанков; посчитано строк: {len(done_ids)}")

    columns = None
    preflighted = False
    totals = {"rows": 0, "ok": 0, "err": 0, "tokens": 0, "cost": 0.0}
    saved_totals = prog.get("totals")
    if isinstance(saved_totals, dict):
        for key in totals:
            if key in saved_totals:
                totals[key] = saved_totals[key]
    elif rows_written:
        # Backward compatibility for runs created before cumulative totals were saved.
        previous = Path(out_path)
        if previous.is_file():
            for old in pd.read_csv(previous, chunksize=model_cfg.chunk_size):
                status = old.get("_status")
                ok = int((status == "ok").sum()) if status is not None else 0
                totals["rows"] += len(old)
                totals["ok"] += ok
                totals["err"] += len(old) - ok
                for column, key in (("_total_tokens", "tokens"), ("_cost", "cost")):
                    if column in old:
                        totals[key] += float(pd.to_numeric(
                            old[column], errors="coerce").fillna(0).sum())
    if progress is not None and completed:
        progress(completed, total)

    for idx, chunk in io_utils.iter_input_chunks(model_cfg):
        if cancelled is not None and cancelled():
            raise AnalysisCancelled("Анализ остановлен пользователем.")
        chunk_start = idx * model_cfg.chunk_size
        already_written = max(0, min(rows_written - chunk_start, len(chunk)))
        if already_written >= len(chunk):
            continue
        pending_chunk = chunk.iloc[already_written:].copy()

        if columns is None:
            columns = io_utils.output_columns(chunk, prompt_cfg, model_cfg.n_samples)

        chunk_ids = [str(x) for x in pending_chunk["_id"].tolist()]
        rows = {cid: pending_chunk.iloc[i].to_dict() for i, cid in enumerate(chunk_ids)}
        items = [(cid, rows[cid]) for cid in chunk_ids if cid not in done_ids]
        resumed_in_chunk = len(chunk_ids) - len(items)
        if progress is not None and resumed_in_chunk:
            progress(completed + resumed_in_chunk, total)

        recs = []
        if items:
            if not preflighted:
                runner._preflight()
                preflighted = True
            recs = runner.process_items(items, desc=f"чанк {idx}")

        # Собрать только ещё не записанный хвост чанка: новые ответы и checkpoint.
        rec_by_id = {str(r["_id"]): r for r in recs}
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
        merged = io_utils.build_merged(pending_chunk, results_df)

        # Сначала дописываем хвост, затем атомарно фиксируем число записанных строк.
        io_utils.append_csv(merged, out_path, columns, write_header=(rows_written == 0))
        written_now = len(pending_chunk)
        rows_written += written_now
        completed += written_now
        resumed_in_chunk = 0
        st = results_df.get("_status")
        ok = int((st == "ok").sum()) if st is not None else 0
        totals["rows"] += written_now
        totals["ok"] += ok
        totals["err"] += written_now - ok
        for col, key in (("_total_tokens", "tokens"), ("_cost", "cost")):
            if col in results_df.columns:
                totals[key] += float(pd.to_numeric(results_df[col], errors="coerce").fillna(0).sum())
        completed_chunks = rows_written // model_cfg.chunk_size
        _save_progress(prog_path, completed_chunks, rows_written, totals)
        print(f"  чанк {idx}: добавлено {written_now} | всего {totals['rows']} "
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
