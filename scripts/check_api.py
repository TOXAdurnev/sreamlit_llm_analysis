"""Быстрая диагностика подключения к LLM: один запрос с коротким таймаутом.

Запуск:  .venv\\Scripts\\python.exe scripts\\check_api.py
Показывает provider/model/base_url, наличие ключа (маскированно) и результат/ошибку.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv()

import llm_pipeline as lp

mc = lp.load_model_config("configs/default/model.yaml")
key = os.getenv("OPENAI_API_KEY")

print("provider :", mc.provider)
print("model    :", mc.model)
print("base_url :", mc.base_url or "(не задан → дефолт api.openai.com)")
print("api_key  :", (key[:6] + "..." + key[-4:]) if key else "(НЕ ЗАДАН)",
      "| длина:", len(key) if key else 0)
print("structured_output:", mc.structured_output)

if mc.provider == "mock":
    print("\nprovider=mock — реальный API не вызывается.")
    sys.exit(0)

if not key or key == "sk-replace-me":
    print("\n[!] Ключ не задан или плейсхолдер. Скопируй .env.example в .env и впиши OPENAI_API_KEY/OPENAI_BASE_URL.")
    sys.exit(1)

print("\nПробую один запрос (timeout=15с, без ретраев)...")
from openai import OpenAI

client = OpenAI(api_key=mc.api_key, base_url=mc.base_url, timeout=15, max_retries=0)
t0 = time.time()
try:
    r = client.chat.completions.create(
        model=mc.model,
        messages=[{"role": "user", "content": "Ответь одним словом: тест"}],
        max_tokens=10,
    )
    print(f"OK за {time.time() - t0:.1f}с -> {r.choices[0].message.content!r}")
    print("Подключение работает. Если §3 всё равно висел — дело в объёме/таймауте, не в связи.")
except Exception as e:  # noqa: BLE001
    print(f"ОШИБКА за {time.time() - t0:.1f}с: {type(e).__name__}: {e}")
    print("\nПодсказки:")
    print("  - ConnectionError/Timeout → недоступен base_url (нужен рабочий прокси/эндпоинт).")
    print("  - AuthenticationError (401) → неверный ключ.")
    print("  - NotFoundError (404) → неверное имя модели для этого эндпоинта.")
    sys.exit(1)
