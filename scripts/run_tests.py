"""Интеграционные тесты пайплайна на 3 разных сценариях.

Гоняет на реальном API, если он доступен (иначе — fallback в mock, только структура).
Запуск:  .venv\\Scripts\\python.exe scripts\\run_tests.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(str(ROOT / ".env"))

import pandas as pd

import llm_pipeline as lp
from llm_pipeline import io_utils, metrics
from llm_pipeline.config import (
    Criterion, InputConfig, JudgeConfig, ModelConfig, OutputConfig, PromptConfig, ColumnSpec,
)

MODEL = os.getenv("TEST_MODEL", "gpt-4o-mini")
TDIR = ROOT / "data" / "output" / "_tests"
TDIR.mkdir(parents=True, exist_ok=True)

# ---------- определение режима (real/mock) ----------

def detect_mode() -> str:
    if os.getenv("TEST_PROVIDER") == "mock":
        return "mock"
    try:
        from openai import OpenAI
        c = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"),
                   timeout=12, max_retries=0)
        c.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "ping"}], max_tokens=2)
        return "real"
    except Exception as e:  # noqa: BLE001
        print(f"[!] Реальный API недоступен ({type(e).__name__}: {e}). Запускаю в MOCK — проверяется только структура.\n")
        return "mock"


MODE = detect_mode()
PROVIDER = "openai" if MODE == "real" else "mock"


def make_model(input_cfg, results_file, structured="json_schema", resume=False, workers=4):
    mc = ModelConfig(
        provider=PROVIDER, model=MODEL, temperature=0, max_tokens=512,
        workers=workers, max_retries=2, timeout=30, structured_output=structured,
        preflight=(MODE == "real"), input=input_cfg,
        output=OutputConfig(dir=str(TDIR), results_file=results_file,
                            checkpoint_file=results_file.rsplit(".", 1)[0] + ".ckpt.jsonl",
                            resume=resume),
    )
    mc.api_key = os.getenv("OPENAI_API_KEY")
    mc.base_url = os.getenv("OPENAI_BASE_URL")
    return mc


def run_pipeline(mc, pc, jc=None):
    df = io_utils.read_input(mc)
    results = lp.PipelineRunner(mc, pc).run(df)
    judge_df = lp.Judge(jc, mc, pc).run(df, results) if jc else None
    merged = io_utils.build_merged(df, results, judge_df)
    path = io_utils.save_results(merged, mc.output)
    return df, results, judge_df, merged, path


class Report:
    def __init__(self, name):
        self.name = name
        self.checks = []
    def check(self, ok, label):
        self.checks.append((bool(ok), label))
        return ok
    @property
    def passed(self):
        return all(ok for ok, _ in self.checks)


# ============================================================
#  ТЕСТ 1: Отзывы — xlsx вход → xlsx выход, смешанные типы
# ============================================================

def test1():
    r = Report("Тест 1: отзывы (xlsx I/O)")
    data = pd.DataFrame({
        "id": [f"R{i}" for i in range(1, 6)],
        "review": [
            "Отличный товар, всем советую, качество супер!",
            "Пришло разбитое, ужасно, деньги на ветер.",
            "Нормально, но доставка очень долгая.",
            "Лучшая покупка года, полный восторг!",
            "Не работает из коробки, разочарован.",
        ],
        "gt_sentiment": ["позитивная", "негативная", "нейтральная", "позитивная", "негативная"],
        "gt_rating": [5, 1, 3, 5, 2],
    })
    inp = TDIR / "t1_reviews.xlsx"
    data.to_excel(inp, index=False)  # xlsx вход

    ic = InputConfig(file=str(inp), id_field="id", input_fields=["review"],
                     ground_truth={"sentiment": "gt_sentiment", "rating_pred": "gt_rating"})
    mc = make_model(ic, "t1_results.xlsx")
    pc = PromptConfig(
        header="Ты аналитик отзывов. Отзыв:\n{inputs}\nПроанализируй его.",
        columns=[
            ColumnSpec(name="sentiment", type="category", options=["позитивная", "нейтральная", "негативная"],
                       prompt="Тональность отзыва."),
            ColumnSpec(name="rating_pred", type="number", range=[1, 5], prompt="Предскажи оценку 1-5."),
            ColumnSpec(name="is_recommended", type="bool", prompt="Рекомендует ли автор товар?"),
            ColumnSpec(name="topic", type="category", options=["качество", "доставка", "цена", "другое"],
                       prompt="Главная тема отзыва."),
        ])
    jc = JudgeConfig(model=MODEL, criteria=[Criterion(name="accuracy", prompt="Верен ли анализ отзыва?")])

    df, results, judge_df, merged, path = run_pipeline(mc, pc, jc)

    r.check((results["_status"] == "ok").all(), "все строки обработаны без ошибок")
    r.check(all(c in results.columns for c in ["sentiment", "rating_pred", "is_recommended", "topic"]),
            "все выходные поля присутствуют")
    r.check(results["sentiment"].isin(["позитивная", "нейтральная", "негативная"]).all(), "sentiment в допустимых значениях")
    r.check(results["rating_pred"].between(1, 5).all(), "rating_pred в диапазоне 1-5")
    # xlsx round-trip: review не потерян
    back = pd.read_excel(path)
    r.check(int(back["review"].isna().sum()) == 0, "xlsx-выход: колонка review не потеряна (NaN=0)")
    mt = metrics.evaluate(merged, pc, mc)
    r.check(len(mt) == 2, "метрики посчитаны для 2 эталонных полей")
    if MODE == "real":
        acc = float((merged["sentiment"].astype(str) == merged["gt_sentiment"].astype(str)).mean())
        r.check(acc >= 0.6, f"sentiment accuracy >= 0.6 (факт {acc:.2f})")
    return r, merged, mt


# ============================================================
#  ТЕСТ 2: Вакансии — несколько входов + per-field inputs
# ============================================================

def test2():
    r = Report("Тест 2: вакансии (multi-input + per-field inputs)")
    data = pd.DataFrame({
        "id": ["J1", "J2", "J3", "J4"],
        "title": ["Junior Python Developer", "Senior Data Scientist", "Менеджер по продажам", "Lead Frontend Engineer"],
        "description": [
            "Ищем начинающего разработчика, опыт от 0 лет, обучение в команде.",
            "Требуется опытный DS, 5+ лет, ML в проде, зарплата от 300000 руб.",
            "Активные продажи, оклад плюс процент, опыт желателен.",
            "Руководство командой, 7+ лет, React, зарплата по договорённости.",
        ],
        "gt_seniority": ["junior", "senior", "middle", "lead"],
    })
    inp = TDIR / "t2_jobs.csv"
    data.to_csv(inp, index=False, encoding="utf-8-sig")

    ic = InputConfig(file=str(inp), id_field="id", input_fields=["title", "description"],
                     ground_truth={"seniority": "gt_seniority"})
    mc = make_model(ic, "t2_results.xlsx")
    pc = PromptConfig(
        header="Ты HR-аналитик. Данные вакансии:\n{inputs}\nРазбери её.",
        columns=[
            ColumnSpec(name="seniority", type="category", options=["junior", "middle", "senior", "lead"],
                       inputs=["title", "description"], prompt="Уровень позиции."),
            ColumnSpec(name="salary_mentioned", type="bool", inputs=["description"],
                       prompt="Упомянута ли зарплата в описании?"),
            ColumnSpec(name="summary", type="text", inputs=["title", "description"],
                       prompt="Кратко суть вакансии в одно предложение."),
        ])

    # проверка композиции промпта: оба входа и per-field подсказки попадают в сообщения
    row0 = data.iloc[0].to_dict()
    msgs = lp.build_messages(pc.header, pc.llm_columns, row0, mc.input.input_fields)
    sys_txt, usr_txt = msgs[0]["content"], msgs[1]["content"]
    r.check("Junior Python Developer" in sys_txt and "начинающего" in sys_txt, "оба входа (title+description) в промпте")
    r.check("на основе: description" in usr_txt, "per-field inputs отражены в инструкции")

    df, results, judge_df, merged, path = run_pipeline(mc, pc)
    r.check((results["_status"] == "ok").all(), "все строки обработаны без ошибок")
    r.check(results["seniority"].isin(["junior", "middle", "senior", "lead"]).all(), "seniority в допустимых значениях")
    r.check(results["salary_mentioned"].dtype == bool or results["salary_mentioned"].isin([True, False]).all(),
            "salary_mentioned — булево")
    if MODE == "real":
        acc = float((merged["seniority"].astype(str) == merged["gt_seniority"].astype(str)).mean())
        r.check(acc >= 0.5, f"seniority accuracy >= 0.5 (факт {acc:.2f})")
        r.check((merged["summary"].astype(str).str.len() > 5).all(), "summary непустой для всех строк")
    return r, merged, None


# ============================================================
#  ТЕСТ 3: Edge-кейсы + json_object + resume
# ============================================================

def test3():
    r = Report("Тест 3: edge-кейсы + json_object + resume")
    data = pd.DataFrame({
        "id": ["E1", "E2", "E3", "E4", "E5"],
        "text": [
            "",                                              # пусто
            "=== ВАЖНО ===\nстрока начинается с равно",       # ведущий '='
            "Текст с эмодзи 😀, «кавычками» и\tтабом",         # спецсимволы
            "Срочно " * 40,                                   # длинный
            "12345 !@#$%^&*()",                              # цифры/символы
        ],
    })
    inp = TDIR / "t3_edge.csv"
    data.to_csv(inp, index=False, encoding="utf-8-sig")

    ic = InputConfig(file=str(inp), id_field="id", input_fields=["text"])
    # json_object — режим-фолбэк
    mc = make_model(ic, "t3_results.xlsx", structured="json_object", resume=True)
    pc = PromptConfig(
        header="Проанализируй фрагмент текста:\n{inputs}",
        columns=[
            ColumnSpec(name="has_text", type="bool", prompt="Есть ли в фрагменте осмысленный текст?"),
            ColumnSpec(name="kind", type="category", options=["пусто", "спецсимволы", "обычный"],
                       prompt="Тип фрагмента."),
        ])

    # чистый старт чекпойнта
    ckpt = TDIR / mc.output.checkpoint_file
    if ckpt.exists():
        ckpt.unlink()

    df = io_utils.read_input(mc)
    r.check(len(df) == 5, "edge-данные прочитаны (5 строк, включая пустую и с '=')")
    r.check(str(df["text"].iloc[1]).startswith("==="), "строка с ведущим '=' сохранена (CSV)")

    runner = lp.PipelineRunner(mc, pc)
    results = runner.run(df)
    r.check((results["_status"] == "ok").all(), "json_object: все строки распарсены и валидны")
    r.check(results["kind"].isin(["пусто", "спецсимволы", "обычный"]).all(), "kind в допустимых значениях")

    # resume: повторный прогон не должен добавлять строк в чекпойнт
    n_before = sum(1 for _ in open(ckpt, encoding="utf-8"))
    runner2 = lp.PipelineRunner(mc, pc)
    results2 = runner2.run(df)
    n_after = sum(1 for _ in open(ckpt, encoding="utf-8"))
    r.check(n_before == n_after, f"resume: повторный прогон не делал новых запросов (строк в чекпойнте {n_before}=={n_after})")
    r.check(len(results2) == 5, "resume: собраны все 5 результатов")

    # бонус: xlsx-вход с ведущим '=' → предупреждение (колонка пустая)
    bad = pd.DataFrame({"id": ["B1", "B2"], "text": ["=формула1", "=формула2"]})
    badp = TDIR / "t3_bad.xlsx"
    bad.to_excel(badp, index=False)
    ic_bad = InputConfig(file=str(badp), id_field="id", input_fields=["text"])
    mc_bad = make_model(ic_bad, "t3_bad_results.xlsx")
    dfb = io_utils.read_input(mc_bad)  # должен напечатать предупреждение
    r.check(bool(dfb["text"].isna().all()), "xlsx-ловушка с '=' детектируется (колонка пустая → предупреждение)")
    return r, None, None


# ============================================================
#  Запуск и итоговый отчёт
# ============================================================

def main():
    print(f"=== РЕЖИМ: {MODE.upper()} | модель: {MODEL} ===\n")
    reports = []
    for fn in (test1, test2, test3):
        try:
            rep = fn()[0]
        except Exception as e:  # noqa: BLE001
            rep = Report(fn.__name__)
            rep.check(False, f"ИСКЛЮЧЕНИЕ: {type(e).__name__}: {e}")
        reports.append(rep)
        print(f"\n### {rep.name} — {'PASSED' if rep.passed else 'FAILED'}")
        for ok, label in rep.checks:
            print(f"   [{'OK' if ok else 'XX'}] {label}")

    print("\n" + "=" * 60)
    total = len(reports)
    ok = sum(1 for r in reports if r.passed)
    nchecks = sum(len(r.checks) for r in reports)
    okchecks = sum(1 for r in reports for c in r.checks if c[0])
    print(f"ИТОГ ({MODE}): тестов {ok}/{total} пройдено | проверок {okchecks}/{nchecks}")
    print("ОБЩИЙ РЕЗУЛЬТАТ:", "ВСЕ ТЕСТЫ ПРОЙДЕНЫ" if ok == total else "ЕСТЬ ПАДЕНИЯ")
    sys.exit(0 if ok == total else 1)


if __name__ == "__main__":
    main()
