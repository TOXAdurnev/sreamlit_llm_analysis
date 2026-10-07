"""§3-§4: параллельный прогон с ретраями, чекпойнтом и сборкой результатов.

Ключевые гарантии:
- 1 строка = 1 запрос; результат несёт свой _id, поэтому параллельность не путает порядок;
- ретраи с экспоненциальным backoff, ошибки делятся на rate_limit / transient / fatal;
- «валидный ответ» = проходит validate_against_schema, иначе повтор;
- checkpoint (JSONL) пишется по мере готовности → прогон можно возобновить (resume).
"""
from __future__ import annotations

import json
import random
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from tqdm.auto import tqdm

from .aggregate import aggregate_samples
from .client import LLMClient
from .config import ModelConfig, PromptConfig, ColumnSpec
from .prompt_builder import build_messages, build_pack_messages
from .schema_builder import build_json_schema, build_pack_schema, validate_against_schema, validate_pack


class AnalysisCancelled(RuntimeError):
    """Cooperative cancellation requested after completed rows were checkpointed."""


def _raise_if_cancelled(cancelled=None):
    if cancelled is not None and cancelled():
        raise AnalysisCancelled("Анализ остановлен пользователем.")


# ---------- ошибки и backoff ----------

def classify_error(exc: Exception) -> str:
    name = type(exc).__name__
    if name == "RateLimitError":
        return "rate_limit"
    if name in {"BadRequestError", "AuthenticationError", "PermissionDeniedError", "NotFoundError"}:
        return "fatal"
    # APITimeoutError, APIConnectionError, InternalServerError, ParseError, прочее
    return "transient"


def sleep_backoff(attempt: int, base: float, kind: str = "transient",
                  cancelled=None):
    delay = base ** attempt
    if kind == "rate_limit":
        delay = max(delay, 5.0)
    deadline = time.monotonic() + delay + random.uniform(0, 0.5)
    while True:
        _raise_if_cancelled(cancelled)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(remaining, 0.2))


# ---------- ограничитель частоты ----------

class RateLimiter:
    """Не чаще rpm запросов в минуту (по интервалу между стартами)."""

    def __init__(self, rpm: int):
        self.min_interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self, cancelled=None):
        if self.min_interval <= 0:
            _raise_if_cancelled(cancelled)
            return
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.min_interval
        while start - now > 0:
            _raise_if_cancelled(cancelled)
            time.sleep(min(start - now, 0.2))
            now = time.monotonic()


# ---------- вызов с ретраями ----------

def call_with_retry(client, messages, api_schema, validate_fn, *, model, temperature,
                    max_tokens, max_retries, backoff_base, rate_limiter=None,
                    cancelled=None) -> dict:
    last_err = None
    for attempt in range(max_retries + 1):
        _raise_if_cancelled(cancelled)
        try:
            if rate_limiter:
                rate_limiter.wait(cancelled)
            data, usage, raw = client.complete(messages, api_schema, model, temperature, max_tokens)
            ok, errors, coerced = validate_fn(data)
            if not ok:
                last_err = "validation: " + "; ".join(errors)
                sleep_backoff(attempt, backoff_base, "transient", cancelled)
                continue
            return {"ok": True, "data": coerced, "usage": usage, "raw": raw,
                    "retries": attempt, "error": None}
        except AnalysisCancelled:
            raise
        except Exception as exc:  # noqa: BLE001
            kind = classify_error(exc)
            last_err = f"{kind}: {exc}"
            if kind == "fatal":
                break
            sleep_backoff(attempt, backoff_base, kind, cancelled)
    return {"ok": False, "data": None,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "raw": None, "retries": max_retries, "error": last_err}


# ---------- параллельная карта ----------

def _result_status(rec):
    """Достаёт (status, error) из записи строки или судьи — для счётчиков в баре."""
    if isinstance(rec, dict):
        if "_status" in rec:
            return rec["_status"], rec.get("_error")
        if "judge_status" in rec:
            return rec["judge_status"], rec.get("judge_error")
    return None, None


def parallel_map(items, fn, workers: int, desc: str = "", progress=None,
                 cancelled=None) -> list:
    results = [None] * len(items)
    if not items:
        return results

    counts = {"ok": 0, "err": 0}
    last_err = {"msg": ""}
    completed = 0
    total_rows = sum(len(item) if isinstance(item, list) else 1 for item in items)

    def _advance(item, record):
        nonlocal completed
        completed += len(item) if isinstance(item, list) else 1
        if progress is not None:
            progress(completed, total_rows)
        _raise_if_cancelled(cancelled)

    def _postfix(rec):
        status, error = _result_status(rec)
        if status is not None:
            counts["ok" if status == "ok" else "err"] += 1
            if status != "ok" and error:
                last_err["msg"] = str(error)[:50]
        post = {"ok": counts["ok"], "err": counts["err"]}
        if last_err["msg"]:
            post["last"] = last_err["msg"]
        return post

    pbar = tqdm(total=len(items), desc=desc)
    try:
        if workers <= 1:
            for i, it in enumerate(items):
                _raise_if_cancelled(cancelled)
                results[i] = fn(it)
                pbar.set_postfix(_postfix(results[i]), refresh=False)
                pbar.update(1)
                _advance(it, results[i])
        else:
            # Keep only one wave of requests in flight. This lets a stop request
            # cancel work that has not reached the API yet instead of submitting
            # the complete table to the executor up front.
            ex = ThreadPoolExecutor(max_workers=workers)
            pending = {}
            next_index = 0

            def submit_available():
                nonlocal next_index
                while next_index < len(items) and len(pending) < workers:
                    _raise_if_cancelled(cancelled)
                    pending[ex.submit(fn, items[next_index])] = next_index
                    next_index += 1

            try:
                submit_available()
                while pending:
                    completed_futures, _ = wait(
                        tuple(pending), return_when=FIRST_COMPLETED)
                    for fut in completed_futures:
                        index = pending.pop(fut)
                        results[index] = fut.result()
                        pbar.set_postfix(_postfix(results[index]), refresh=False)
                        pbar.update(1)
                        _advance(items[index], results[index])
                    submit_available()
            except BaseException:
                for future in pending:
                    future.cancel()
                ex.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                ex.shutdown(wait=True)
    finally:
        pbar.close()
    return results


# ---------- regex-столбцы (детерминированные) ----------

def compute_regex_columns(regex_columns: list[ColumnSpec], row: dict) -> dict:
    out = {}
    for c in regex_columns:
        if c.inputs:
            text = "\n".join(str(row.get(f, "")) for f in c.inputs)
        else:
            text = "\n".join(str(v) for v in row.values())
        count = len(re.findall(c.pattern, text)) if c.pattern else 0
        count = count or 1  # нет меток → считаем как минимум один диалог
        if c.range:
            count = max(int(c.range[0]), min(count, int(c.range[1])))
        out[c.name] = count
    return out


# ---------- оркестратор ----------

class PipelineRunner:
    def __init__(self, model_cfg: ModelConfig, prompt_cfg: PromptConfig, progress=None,
                 cancelled=None):
        self.mc = model_cfg
        self.pc = prompt_cfg
        self.progress = progress
        self.cancelled = cancelled
        self.client = LLMClient(
            provider=model_cfg.provider, api_key=model_cfg.api_key,
            base_url=model_cfg.base_url, timeout=model_cfg.timeout,
            structured_output=model_cfg.structured_output,
        )
        self.api_schema = build_json_schema(prompt_cfg.columns, wire=True)   # на API (без границ)
        self.val_schema = build_json_schema(prompt_cfg.columns, wire=False)  # для проверки (с границами)
        # mock-генератору отдаём схему с границами, чтобы значения проходили валидацию
        self._client_schema = self.val_schema if model_cfg.provider == "mock" else self.api_schema
        # схемы для pack-режима (N строк в одном запросе)
        self.pack_api_schema = build_pack_schema(prompt_cfg.columns, wire=True)
        self.pack_val_schema = build_pack_schema(prompt_cfg.columns, wire=False)
        self._pack_client_schema = self.pack_val_schema if model_cfg.provider == "mock" else self.pack_api_schema
        self.rate_limiter = RateLimiter(model_cfg.rate_limit_rpm)
        self._ckpt_lock = threading.Lock()
        self._ckpt_path = Path(model_cfg.output.dir) / model_cfg.output.checkpoint_file
        self._ckpt_path.parent.mkdir(parents=True, exist_ok=True)  # папка выхода профиля

    def _check_cancelled(self):
        _raise_if_cancelled(self.cancelled)

    # ----- чекпойнт -----
    def _load_done_ids(self) -> set:
        done = set()
        if self.mc.output.resume and self._ckpt_path.exists():
            for rec in self._iter_ckpt():
                if rec.get("_status") == "ok":
                    done.add(str(rec.get("_id")))
        return done

    def _iter_ckpt(self):
        with open(self._ckpt_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    def _append_ckpt(self, rec: dict):
        with self._ckpt_lock:
            with open(self._ckpt_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ----- общие помощники записи строки -----
    def _cost(self, usage: dict) -> float:
        """Стоимость запроса по прайсингу (0 = не считаем)."""
        return (usage.get("prompt_tokens", 0) / 1000 * self.mc.pricing.input_per_1k
                + usage.get("completion_tokens", 0) / 1000 * self.mc.pricing.output_per_1k)

    @staticmethod
    def _meta(*, status, error, retries, samples, confidence, usage, cost, latency,
              pack_size=1) -> dict:
        """Единый набор мета-полей строки — один источник правды (ср. io_utils.output_columns)."""
        return {
            "_status": status,
            "_error": error,
            "_retries": retries,
            "_samples": samples,
            "_confidence": confidence,
            "_pack_size": pack_size,
            "_prompt_tokens": usage["prompt_tokens"],
            "_completion_tokens": usage["completion_tokens"],
            "_total_tokens": usage["total_tokens"],
            "_cost": round(cost, 6),
            "_latency_s": latency,
        }

    # ----- обработка строки -----
    def _process_row(self, item) -> dict:
        self._check_cancelled()
        rid, row = item
        t0 = time.monotonic()
        rec = {"_id": rid}
        rec.update(compute_regex_columns(self.pc.regex_columns, row))

        llm_cols = self.pc.llm_columns
        n = max(1, self.mc.n_samples)
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        retries_total, error, confidence, n_ok = 0, None, 1.0, 0
        status = "ok"

        if llm_cols:
            messages = build_messages(
                self.pc.header, llm_cols, row, self.mc.input.input_fields,
                examples=self.pc.examples,
                json_object_mode=self.client.json_object_mode,
            )
            temp = self.mc.temperature if n == 1 else self.mc.sample_temperature
            samples = []
            for _ in range(n):
                self._check_cancelled()
                res = call_with_retry(
                    self.client, messages, self._client_schema,
                    validate_fn=lambda d: validate_against_schema(self.val_schema, d),
                    model=self.mc.model, temperature=temp,
                    max_tokens=self.mc.max_tokens, max_retries=self.mc.max_retries,
                    backoff_base=self.mc.backoff_base, rate_limiter=self.rate_limiter,
                    cancelled=self.cancelled,
                )
                retries_total += res["retries"]
                for k in usage:
                    usage[k] += res["usage"].get(k, 0)
                if res["ok"]:
                    samples.append(res["data"])
                else:
                    error = res["error"]

            n_ok = len(samples)
            if samples:
                if n == 1:
                    rec.update(samples[0])
                else:
                    agg, conf = aggregate_samples(llm_cols, samples)
                    rec.update(agg)
                    if conf:
                        confidence = round(sum(conf.values()) / len(conf), 3)
                    for field, c in conf.items():
                        rec[f"{field}_conf"] = c
                error = None
            else:
                status = "error"

        rec.update(self._meta(
            status=status, error=error, retries=retries_total, samples=n_ok,
            confidence=confidence, usage=usage, cost=self._cost(usage),
            latency=round(time.monotonic() - t0, 3),
        ))
        self._append_ckpt(rec)
        return rec

    # ----- обработка пакета (N строк в одном запросе) -----
    def _process_pack(self, pack) -> list:
        """pack: [(id, row), ...]. Один запрос на N строк; при рассинхроне — фолбэк построчно.

        Учёт usage/стоимости на пакет делим поровну по строкам (//n, cost/n, общий latency) —
        осознанная аппроксимация: точных пер-строчных токенов у пакетного ответа нет.
        """
        self._check_cancelled()
        n = len(pack)
        llm_cols = self.pc.llm_columns
        if not llm_cols or n == 1:
            return [self._process_row(it) for it in pack]

        t0 = time.monotonic()
        numbered = [(i + 1, pack[i][1]) for i in range(n)]
        messages = build_pack_messages(
            self.pc.header, llm_cols, numbered, self.mc.input.input_fields,
            json_object_mode=self.client.json_object_mode,
        )
        res = call_with_retry(
            self.client, messages, self._pack_client_schema,
            validate_fn=lambda d: validate_pack(self.pack_val_schema, d, n),
            model=self.mc.model, temperature=self.mc.temperature,
            max_tokens=self.mc.max_tokens, max_retries=self.mc.max_retries,
            backoff_base=self.mc.backoff_base, rate_limiter=self.rate_limiter,
            cancelled=self.cancelled,
        )
        if not res["ok"]:
            return [self._process_row(it) for it in pack]  # надёжный фолбэк построчно

        mapping = res["data"]  # {row_id: {поля}}
        u = res["usage"]
        pack_lat = round(time.monotonic() - t0, 3)
        row_cost = self._cost(u) / n
        row_usage = {k: u[k] // n for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
        recs = []
        for rid in range(1, n + 1):
            cid, row = pack[rid - 1]
            rec = {"_id": cid}
            rec.update(compute_regex_columns(self.pc.regex_columns, row))
            rec.update(mapping.get(rid, {}))
            rec.update(self._meta(
                status="ok", error=None, retries=res["retries"], samples=1,
                confidence=1.0, usage=row_usage, cost=row_cost, latency=pack_lat, pack_size=n,
            ))
            self._append_ckpt(rec)
            recs.append(rec)
        return recs

    def process_items(self, items, desc="") -> list:
        """Обработать (id, row): построчно или пакетами по pack_size (pack с фолбэком на 1)."""
        ps = self.mc.effective_pack_size
        if ps > 1 and self.mc.n_samples > 1:
            print("[!] pack_size>1 несовместим с n_samples>1 — пакет отключён, идём построчно.")
            ps = 1  # pack несовместим с self-consistency
        if ps <= 1 or not self.pc.llm_columns:
            return parallel_map(items, self._process_row, self.mc.workers, desc=desc,
                                progress=self.progress, cancelled=self.cancelled)
        packs = [items[i:i + ps] for i in range(0, len(items), ps)]
        pack_recs = parallel_map(packs, self._process_pack, self.mc.workers, desc=desc,
                                 progress=self.progress, cancelled=self.cancelled)
        return [r for pack in pack_recs for r in pack]

    # ----- префлайт -----
    def _preflight(self):
        """Один минимальный запрос перед прогоном: при проблеме связи/ключа/модели
        падаем понятной ошибкой за секунды, а не висим минутами на ретраях."""
        if self.mc.provider != "openai" or not self.mc.preflight:
            return
        from openai import OpenAI
        test = OpenAI(api_key=self.mc.api_key, base_url=self.mc.base_url,
                      timeout=min(self.mc.timeout, 15), max_retries=0)
        try:
            test.chat.completions.create(
                model=self.mc.model,
                messages=[{"role": "user", "content": "ping"}],
                max_tokens=5,
            )
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "Префлайт-проверка связи не прошла — прогон остановлен, чтобы не висеть.\n"
                f"  причина : {type(exc).__name__}: {exc}\n"
                f"  base_url: {self.mc.base_url or 'дефолт api.openai.com'}\n"
                f"  model   : {self.mc.model}\n"
                "  Проверь API-ключ, Base URL и имя модели в интерфейсе."
            ) from exc

    def _report_errors(self, df):
        if "_status" not in df.columns:
            return
        errs = df[df["_status"] != "ok"]
        if len(errs) == 0:
            return
        print(f"\n[!] Ошибок: {len(errs)}/{len(df)}. Частые причины:")
        top = errs["_error"].fillna("?").astype(str).str.slice(0, 90).value_counts().head(5)
        for msg, cnt in top.items():
            print(f"    {cnt}x  {msg}")

    # ----- запуск -----
    def run(self, df):
        self._check_cancelled()
        done = self._load_done_ids()
        input_ids = {str(value) for value in df["_id"].tolist()}
        done_in_input = done & input_ids
        items = [(str(r["_id"]), r.to_dict()) for _, r in df.iterrows()
                 if str(r["_id"]) not in done_in_input]
        if done_in_input:
            print(f"[resume] пропущено уже посчитанных: {len(done_in_input)}")
        original_progress = self.progress
        if original_progress is not None and done_in_input:
            original_progress(len(done_in_input), len(df))
            self.progress = lambda completed, _total: original_progress(
                min(len(done_in_input) + completed, len(df)), len(df))
        try:
            if items:
                self._check_cancelled()
                self._preflight()
                self.process_items(items, desc="LLM-анализ")
        finally:
            self.progress = original_progress
        result = self._collect()
        if not result.empty and "_id" in result:
            result = result[result["_id"].astype(str).isin(input_ids)].copy()
        self._report_errors(result)
        return result

    def _collect(self):
        import pandas as pd
        rows = {}
        if self._ckpt_path.exists():
            for rec in self._iter_ckpt():
                rows[str(rec.get("_id"))] = rec  # последняя запись по id побеждает
        return pd.DataFrame(list(rows.values()))
