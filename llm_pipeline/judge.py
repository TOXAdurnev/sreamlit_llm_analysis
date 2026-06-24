"""§5: LLM-as-judge — независимая перепроверка результатов анализа."""
from __future__ import annotations

from .client import LLMClient
from .config import JudgeConfig, ModelConfig, PromptConfig
from .runner import RateLimiter, call_with_retry, parallel_map
from .schema_builder import validate_against_schema


def build_judge_schema(jc: JudgeConfig, wire: bool = False) -> dict:
    """Каждый критерий → {<name>_score: 1-5, <name>_comment} + overall_verdict + overall_comment."""
    props, required = {}, []
    for c in jc.criteria:
        score = {"type": "integer", "description": c.prompt}
        if not wire:
            score["minimum"], score["maximum"] = 1, 5
        props[f"{c.name}_score"] = score
        props[f"{c.name}_comment"] = {"type": "string", "description": "обоснование оценки"}
        required += [f"{c.name}_score", f"{c.name}_comment"]
    props["overall_verdict"] = {"type": "string", "enum": list(jc.verdict_options),
                                "description": jc.verdict_prompt}
    props["overall_comment"] = {"type": "string", "description": "итоговое обоснование"}
    required += ["overall_verdict", "overall_comment"]
    return {"type": "object", "properties": props, "required": required,
            "additionalProperties": False}


_SYSTEM = (
    "Ты — старший аудитор качества контакт-центра. Тебе дан фрагмент исходных данных, "
    "результат анализа другой LLM и (опционально) эталон. Оцени качество анализа строго "
    "и объективно по каждому критерию (балл 1-5) и дай общий вердикт."
)


def _messages(inputs_block, produced_block, reference_block, criteria_block):
    parts = ["=== Исходные данные ===", inputs_block,
             "\n=== Результат анализа LLM ===", produced_block]
    if reference_block:
        parts += ["\n=== Эталон ===", reference_block]
    parts += ["\n=== Оцени по критериям (1-5) ===", criteria_block]
    return [{"role": "system", "content": _SYSTEM},
            {"role": "user", "content": "\n".join(parts)}]


class Judge:
    def __init__(self, judge_cfg: JudgeConfig, model_cfg: ModelConfig, prompt_cfg: PromptConfig):
        self.jc = judge_cfg
        self.mc = model_cfg
        self.pc = prompt_cfg
        self.client = LLMClient(
            provider=model_cfg.provider, api_key=model_cfg.api_key,
            base_url=model_cfg.base_url, timeout=model_cfg.timeout,
            structured_output=model_cfg.structured_output,
        )
        self.api_schema = build_judge_schema(judge_cfg, wire=True)
        self.val_schema = build_judge_schema(judge_cfg, wire=False)
        self._client_schema = self.val_schema if model_cfg.provider == "mock" else self.api_schema
        self.rate_limiter = RateLimiter(model_cfg.rate_limit_rpm)
        self._criteria_block = "\n".join(f"- {c.name}: {c.prompt}" for c in judge_cfg.criteria)

    def _inputs(self, in_row: dict) -> str:
        return "\n".join(f"{f}: {in_row.get(f, '')}" for f in self.mc.input.input_fields)

    def _produced(self, res_row: dict) -> str:
        return "\n".join(f"{c.name}: {res_row.get(c.name, '')}" for c in self.pc.columns)

    def _reference(self, in_row: dict) -> str:
        gt = self.mc.input.ground_truth
        return "\n".join(f"{out}: {in_row.get(col, '')}" for out, col in gt.items() if col in in_row)

    def _process(self, item) -> dict:
        rid, in_row, res_row = item
        messages = _messages(self._inputs(in_row), self._produced(res_row),
                             self._reference(in_row), self._criteria_block)
        res = call_with_retry(
            self.client, messages, self._client_schema,
            validate_fn=lambda d: validate_against_schema(self.val_schema, d),
            model=self.jc.model, temperature=self.jc.temperature,
            max_tokens=self.jc.max_tokens, max_retries=self.mc.max_retries,
            backoff_base=self.mc.backoff_base, rate_limiter=self.rate_limiter,
        )
        rec = {"_id": rid, "judge_status": "ok" if res["ok"] else "error",
               "judge_error": res["error"]}
        if res["ok"]:
            rec.update({f"judge_{k}": v for k, v in res["data"].items()})
        return rec

    def run(self, input_df, results_df):
        import pandas as pd
        if not self.jc.enabled:
            return pd.DataFrame()
        in_by_id = {str(r["_id"]): r.to_dict() for _, r in input_df.iterrows()}
        items = [(str(rr["_id"]), in_by_id.get(str(rr["_id"]), {}), rr.to_dict())
                 for _, rr in results_df.iterrows() if rr.get("_status") == "ok"]
        recs = parallel_map(items, self._process, self.mc.workers, desc="Судья")
        return pd.DataFrame(recs)
