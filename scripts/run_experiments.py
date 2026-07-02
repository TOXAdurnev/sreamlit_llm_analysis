"""10 тестовых прогонов пайплайна в разных режимах/задачах + сводный отчёт.

Гоняет матрицу конфигураций (одиночные, батчи, чанки, комбо, self-consistency, json-mode,
few-shot on/off) по трём профилям (default/reviews/tickets), каждый — в изолированную папку,
считает судью и метрики, логирует через tracking.log_run и сводит всё в таблицу (compare_runs).

  реальный API:  .venv\\Scripts\\python.exe scripts\\run_experiments.py
  сухой прогон:  .venv\\Scripts\\python.exe scripts\\run_experiments.py --dry   (mock, без API)
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(str(ROOT / ".env"))

# матрица прогонов: (имя, профиль, оверрайды, описание режима)
RUNS = [
    ("01_default_single",        "default", {},                                 "обычный: 1 строка = 1 запрос"),
    ("02_default_pack5",         "default", {"pack_size": 5},                    "батчи по 5 строк/запрос"),
    ("03_default_chunk10",       "default", {"chunk_size": 10},                  "потоковые чанки по 10"),
    ("04_default_chunk10_pack5", "default", {"chunk_size": 10, "pack_size": 5},  "чанки + батчи"),
    ("05_default_selfconsist",   "default", {"n_samples": 3},                    "self-consistency n=3"),
    ("06_default_jsonobject",    "default", {"structured_output": "json_object"},"JSON-mode (фолбэк)"),
    ("07_default_nofewshot",     "default", {"examples_off": True},              "без few-shot (абляция)"),
    ("08_reviews_single",        "reviews", {},                                  "новая задача: отзывы"),
    ("09_reviews_chunk8_pack4",  "reviews", {"chunk_size": 8, "pack_size": 4},   "отзывы: чанки + батчи"),
    ("10_tickets_pack5",         "tickets", {"pack_size": 5},                    "новая задача: триаж, батчи"),
]

EXP_DIR = Path("data/output/exp")
RUNS_DIR = EXP_DIR / "runs"          # изолированный журнал именно этого эксперимента
PRICING = (0.00015, 0.0006)          # gpt-4o-mini USD/1K (вход, выход)


def _apply(mc, pc, overrides, dry):
    """Применить оверрайды к копиям конфигов."""
    mc.pricing.input_per_1k, mc.pricing.output_per_1k = PRICING
    mc.output.results_file = "results.csv"      # chunk требует .csv; full тоже ок
    for key in ("chunk_size", "pack_size", "n_samples", "structured_output"):
        if key in overrides:
            setattr(mc, key, overrides[key])
    if overrides.get("examples_off"):
        pc.examples = []
    mc.workers = min(mc.workers, 4)      # троттлинг: судья на gpt-4o чувствителен к TPM (429)
    if dry:
        mc.provider = "mock"
        mc.preflight = False
        mc.max_retries, mc.backoff_base = 1, 1   # mock pack -> быстрый фолбэк
    return mc, pc


def _run_one(name, profile, overrides, note, base, dry, judge_only=False):
    import pandas as pd
    import llm_pipeline as lp
    from llm_pipeline import metrics, tracking

    mc, pc, jc = (base[profile][0].model_copy(deep=True),
                  base[profile][1].model_copy(deep=True),
                  base[profile][2].model_copy(deep=True))
    mc, pc = _apply(mc, pc, overrides, dry)
    jc.comments = False                  # лёгкий судья (только баллы) — меньше токенов, реже 429

    out_dir = EXP_DIR / name
    mc.output.dir = str(out_dir)
    mc.output.resume = False

    if judge_only:                       # анализ уже посчитан — берём results.csv, гоним только судью
        merged = pd.read_csv(out_dir / "results.csv")
        input_df = results_df = merged
        mode = "chunk" if mc.chunk_size > 0 else "full"
    else:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        res = lp.run_pipeline(mc, pc)
        mode = res["mode"]
        if res["df"] is not None:          # full-режим
            merged, input_df, results_df = res["df"], res["input_df"], res["results_df"]
        else:                              # chunk-режим: результат только в CSV, читаем обратно
            merged = pd.read_csv(res["output"])
            input_df = results_df = merged  # judge принимает один df и как вход, и как результаты

    judge_df = lp.Judge(jc, mc, pc).run(input_df, results_df)
    run_id, _ = tracking.log_run(mc, pc, jc, merged, judge_df,
                                 runs_dir=str(RUNS_DIR), notes=f"{name}: {note}")

    cost = metrics.cost_summary(merged)
    mt = metrics.evaluate(merged, pc, mc)
    jsum = metrics.judge_summary(judge_df)

    # компактная точность по эталону: acc для категорий/bool, MAE для чисел
    acc_bits = []
    for _, r in mt.iterrows():
        if r.get("n", 0) and "accuracy" in r and r["accuracy"] == r["accuracy"]:
            acc_bits.append(f"{r['field']}={r['accuracy']:.2f}")
        elif r.get("n", 0) and "MAE" in r and r["MAE"] == r["MAE"]:
            acc_bits.append(f"{r['field']}(MAE)={r['MAE']:.2f}")

    apk = merged["_pack_size"].dropna()
    return {
        "run": name, "profile": profile, "note": note, "mode": mode,
        "chunk": overrides.get("chunk_size", 0), "pack": overrides.get("pack_size", 0),
        "n_samples": overrides.get("n_samples", 1),
        "fewshot": "off" if overrides.get("examples_off") else "on",
        "rows": cost["rows"], "ok": cost["ok"], "err": cost["errors"],
        "avg_pack": round(apk.mean(), 1) if len(apk) else None,
        "tokens": cost["total_tokens"], "cost$": cost["cost_usd"],
        "lat_s": cost["avg_latency_s"], "conf": cost.get("avg_confidence"),
        "accuracy": " ".join(acc_bits) or "—",
        "verdicts": jsum.get("verdict_counts", {}),
        "run_id": run_id,
    }


def main():
    ap = argparse.ArgumentParser(description="10 тестовых прогонов + сводка")
    ap.add_argument("--dry", action="store_true", help="mock вместо реального API (проверка)")
    ap.add_argument("--only", default="", help="запустить только прогоны с этими подстроками (через запятую)")
    ap.add_argument("--judge-only", action="store_true",
                    help="не гонять анализ заново — взять results.csv и посчитать только судью+метрики")
    args = ap.parse_args()

    if args.dry:
        os.environ["LLM_PROVIDER"] = "mock"
    import pandas as pd
    import llm_pipeline as lp
    from llm_pipeline import tracking

    # базовые профили — грузим по одному разу
    profiles = sorted({p for _, p, _, _ in RUNS})
    base = {p: lp.load_profile(p) for p in profiles}

    if RUNS_DIR.exists():
        shutil.rmtree(RUNS_DIR)      # чистый журнал именно этого эксперимента
    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    only = [s.strip() for s in args.only.split(",") if s.strip()]
    todo = [r for r in RUNS if not only or any(s in r[0] for s in only)]

    rows = []
    for i, (name, profile, overrides, note) in enumerate(todo, 1):
        print(f"\n{'='*70}\n[{i}/{len(todo)}] {name}  ({profile}: {note})\n{'='*70}")
        try:
            rows.append(_run_one(name, profile, overrides, note, base, args.dry,
                                 judge_only=args.judge_only))
        except Exception as exc:  # noqa: BLE001
            print(f"[!] прогон {name} упал: {type(exc).__name__}: {exc}")
            rows.append({"run": name, "profile": profile, "note": note, "mode": "FAILED",
                         "err": str(exc)[:80]})

    # сводная таблица
    summary = pd.DataFrame(rows)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(EXP_DIR / "summary.csv", index=False, encoding="utf-8-sig")

    cols = ["run", "profile", "mode", "chunk", "pack", "avg_pack", "n_samples", "fewshot",
            "rows", "ok", "err", "tokens", "cost$", "lat_s", "conf", "accuracy", "verdicts"]
    show = summary[[c for c in cols if c in summary.columns]]
    print(f"\n\n{'#'*70}\n#  СВОДКА 10 ПРОГОНОВ\n{'#'*70}")
    with pd.option_context("display.max_colwidth", 40, "display.width", 200):
        print(show.to_string(index=False))

    comp = tracking.compare_runs(str(RUNS_DIR))
    comp.to_csv(EXP_DIR / "comparison.csv", index=False, encoding="utf-8-sig")
    print(f"\nсводка -> {EXP_DIR/'summary.csv'}  |  метрики прогонов -> {EXP_DIR/'comparison.csv'}")
    print(f"прогонов записано в журнал: {len(comp)}")


if __name__ == "__main__":
    main()
