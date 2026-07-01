"""Прогон профиля из CLI — режим (чанки/батчи) берётся из model.yaml.

Режим выбирается конфигом (chunk_size, pack_size); скрипт просто зовёт lp.run_pipeline:
  chunk_size>0 → потоковый чанк-режим (resumable, для больших CSV);
  chunk_size=0 → весь файл в память.

Примеры:
  .venv\\Scripts\\python.exe scripts\\run_stream.py --profile segmentation --estimate
  .venv\\Scripts\\python.exe scripts\\run_stream.py --profile segmentation

Повторный запуск чанк-режима = resume (готовые чанки пропускаются). Можно гнать в фоне.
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

import llm_pipeline as lp
from llm_pipeline import stream


def main():
    ap = argparse.ArgumentParser(description="Чанк-прогон большого CSV по профилю")
    ap.add_argument("--profile", default="segmentation", help="имя профиля в configs/")
    ap.add_argument("--estimate", action="store_true", help="только оценка токенов/стоимости")
    args = ap.parse_args()

    mc, pc, jc = lp.load_profile(args.profile)
    print(f"профиль: {args.profile} | модель: {mc.model} | chunk_size: {mc.chunk_size} "
          f"| pack_size: {mc.effective_pack_size} | workers: {mc.workers} "
          f"| выход: {mc.output.dir}/{mc.output.results_file}")

    if args.estimate:
        stream.estimate(mc, pc)
        return

    lp.run_pipeline(mc, pc)  # режим (чанки/весь файл) выбирается из конфига


if __name__ == "__main__":
    main()
