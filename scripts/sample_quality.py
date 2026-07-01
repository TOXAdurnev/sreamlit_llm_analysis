"""Судья + метрики на случайной выборке из выходного CSV чанк-прогона.

Заменяет инлайн-судью на 1М строк: берём случайный сэмпл из результата и прогоняем судью
(и метрики по эталону, если он есть) только на нём.

Пример:  .venv\\Scripts\\python.exe scripts\\sample_quality.py --profile segmentation --n 1000
"""
from __future__ import annotations

import argparse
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


def _sampled(out_path: str, n: int) -> pd.DataFrame:
    """Быстрый случайный сэмпл ~n строк без загрузки всего файла в память."""
    with open(out_path, encoding="utf-8") as f:
        total = max(sum(1 for _ in f) - 1, 1)
    frac = min(1.0, n / total)
    parts = [chunk.sample(frac=frac, random_state=42)
             for chunk in pd.read_csv(out_path, chunksize=100_000)]
    return pd.concat(parts).reset_index(drop=True) if parts else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(description="Судья + метрики на выборке результата")
    ap.add_argument("--profile", default="segmentation")
    ap.add_argument("--n", type=int, default=1000, help="размер выборки")
    args = ap.parse_args()

    mc, pc, jc = lp.load_profile(args.profile)
    out_path = str(Path(mc.output.dir) / mc.output.results_file)
    if not Path(out_path).exists():
        print(f"[!] Нет файла результата: {out_path}. Сначала прогони run_stream.py.")
        return

    sample = _sampled(out_path, args.n)
    if "_id" not in sample.columns:
        sample = io_utils.prepare_ids(sample, "auto")
    print(f"выборка: {len(sample)} строк из результата {out_path}")

    # sample содержит и входные поля, и выходные + _status → годится и как input_df, и как results_df
    judge_df = lp.Judge(jc, mc, pc).run(sample, sample)
    print("\nСУДЬЯ (агрегаты):", metrics.judge_summary(judge_df))

    if mc.input.ground_truth:
        print("\nМЕТРИКИ ПО ЭТАЛОНУ:")
        print(metrics.evaluate(sample, pc, mc).to_string(index=False))
    else:
        print("\n(эталон не задан в model.yaml → метрики по эталону пропущены)")


if __name__ == "__main__":
    main()
