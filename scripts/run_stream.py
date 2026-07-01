"""Потоковый чанк-прогон профиля над большим CSV (resumable).

Примеры:
  .venv\\Scripts\\python.exe scripts\\run_stream.py --profile segmentation --estimate
  .venv\\Scripts\\python.exe scripts\\run_stream.py --profile segmentation

Повторный запуск = resume (готовые чанки пропускаются). Можно гнать в фоне.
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
          f"| workers: {mc.workers} | выход: {mc.output.dir}/{mc.output.results_file}")

    if args.estimate:
        stream.estimate(mc, pc)
        return

    if mc.chunk_size <= 0:
        print("[!] chunk_size=0 в model.yaml — для чанк-режима укажи chunk_size>0 (напр. 5000).")
        return

    stream.run_streaming(mc, pc)


if __name__ == "__main__":
    main()
