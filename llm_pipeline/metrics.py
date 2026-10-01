"""§6: метрики — сравнение с эталоном, агрегаты судьи, стоимость/токены.

На вход — merged-датафрейм (исходные колонки + результаты), где есть и
предсказания (имена выходных полей), и эталон (колонки из ground_truth).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ColumnSpec, ModelConfig, PromptConfig


def text_similarity(left: object, right: object) -> float:
    """Token-set similarity with a standard-library fallback for local installs."""
    try:
        from rapidfuzz import fuzz
        return fuzz.token_set_ratio(str(left), str(right)) / 100
    except ImportError:
        from difflib import SequenceMatcher
        a = " ".join(sorted(set(str(left).lower().split())))
        b = " ".join(sorted(set(str(right).lower().split())))
        return SequenceMatcher(None, a, b).ratio()


def _series(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col] if col in df.columns else pd.Series([np.nan] * len(df), index=df.index)


def evaluate_field(col: ColumnSpec, y_pred: pd.Series, y_true: pd.Series) -> dict:
    mask = y_true.notna() & y_pred.notna()
    yt, yp = y_true[mask], y_pred[mask]
    n = int(mask.sum())
    # n = по скольким строкам посчитана метрика (есть и эталон, и предсказание); of = всего строк
    base = {"field": col.name, "type": col.type, "n": n, "of": int(len(y_true))}
    if n == 0:
        return {**base, "note": "нет пар предсказание/эталон"}

    if col.type in {"category", "bool"}:
        from sklearn.metrics import accuracy_score, f1_score
        yt2, yp2 = yt.astype(str), yp.astype(str)
        return {**base,
                "accuracy": round(accuracy_score(yt2, yp2), 4),
                "f1_macro": round(f1_score(yt2, yp2, average="macro", zero_division=0), 4)}

    if col.type == "number":
        from sklearn.metrics import mean_absolute_error, mean_squared_error
        yt2 = pd.to_numeric(yt, errors="coerce")
        yp2 = pd.to_numeric(yp, errors="coerce")
        m = yt2.notna() & yp2.notna()
        if m.sum() == 0:
            return {**base, "n": 0, "note": "нет числовых пар"}
        corr = float(np.corrcoef(yt2[m], yp2[m])[0, 1]) if m.sum() > 1 else float("nan")
        return {**base, "n": int(m.sum()),
                "MAE": round(mean_absolute_error(yt2[m], yp2[m]), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(yt2[m], yp2[m]))), 4),
                "corr": round(corr, 4) if corr == corr else None}

    # text
    sims = [text_similarity(a, b) for a, b in zip(yt, yp)]
    exact = float((yt.astype(str).values == yp.astype(str).values).mean())
    return {**base, "exact_match": round(exact, 4), "fuzzy_mean": round(float(np.mean(sims)), 4)}


def evaluate(merged: pd.DataFrame, prompt_cfg: PromptConfig, model_cfg: ModelConfig) -> pd.DataFrame:
    gt = model_cfg.input.ground_truth
    rows = []
    for col in prompt_cfg.columns:
        if col.name not in gt:
            continue
        rows.append(evaluate_field(col, _series(merged, col.name), _series(merged, gt[col.name])))
    return pd.DataFrame(rows)


def confusion(merged: pd.DataFrame, pred_col: str, gt_col: str) -> pd.DataFrame:
    from sklearn.metrics import confusion_matrix
    yp = _series(merged, pred_col)
    yt = _series(merged, gt_col)
    mask = yt.notna() & yp.notna()  # сначала отсекаем NaN (надёжно), потом в строки
    yt, yp = yt[mask].astype(str), yp[mask].astype(str)
    labels = sorted(set(yt) | set(yp))
    cm = confusion_matrix(yt, yp, labels=labels)
    return pd.DataFrame(cm, index=[f"эталон:{l}" for l in labels],
                        columns=[f"pred:{l}" for l in labels])


def cost_summary(merged: pd.DataFrame) -> dict:
    def s(col):
        return float(pd.to_numeric(_series(merged, col), errors="coerce").fillna(0).sum())
    n = len(merged)
    ok = int((_series(merged, "_status") == "ok").sum())
    lat = pd.to_numeric(_series(merged, "_latency_s"), errors="coerce")
    conf = pd.to_numeric(_series(merged, "_confidence"), errors="coerce")
    return {
        "rows": n, "ok": ok, "errors": n - ok,
        "prompt_tokens": int(s("_prompt_tokens")),
        "completion_tokens": int(s("_completion_tokens")),
        "total_tokens": int(s("_total_tokens")),
        "cost_usd": round(s("_cost"), 4),
        "total_retries": int(s("_retries")),
        "avg_latency_s": round(float(lat.mean()) if lat.notna().any() else 0.0, 3),
        "avg_confidence": round(float(conf.mean()), 3) if conf.notna().any() else None,
    }


def judge_summary(judge_df: pd.DataFrame) -> dict:
    if judge_df is None or len(judge_df) == 0:
        return {}
    out = {}
    if "judge_overall_verdict" in judge_df.columns:
        out["verdict_counts"] = judge_df["judge_overall_verdict"].value_counts().to_dict()
    for col in judge_df.columns:
        if col.endswith("_score"):
            out[f"avg_{col}"] = round(float(pd.to_numeric(judge_df[col], errors="coerce").mean()), 3)
    return out


# ---------- графики (matplotlib импортируется лениво) ----------

def plot_confusion(merged, pred_col, gt_col, ax=None):
    import matplotlib.pyplot as plt
    cm = confusion(merged, pred_col, gt_col)
    if ax is None:
        _, ax = plt.subplots(figsize=(4 + 0.4 * len(cm), 3 + 0.4 * len(cm)))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(cm.columns)), cm.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(cm.index)), cm.index)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm.values[i, j], ha="center", va="center")
    ax.set_title(f"Confusion: {pred_col}")
    return ax


def plot_score_hist(judge_df, ax=None):
    import matplotlib.pyplot as plt
    score_cols = [c for c in judge_df.columns if c.endswith("_score")]
    if not score_cols:
        return None
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3))
    for c in score_cols:
        vals = pd.to_numeric(judge_df[c], errors="coerce").dropna()
        ax.hist(vals, bins=range(1, 7), alpha=0.5, label=c.replace("judge_", "").replace("_score", ""))
    ax.set_xlabel("балл судьи (1-5)")
    ax.set_ylabel("кол-во")
    ax.legend(fontsize=8)
    ax.set_title("Распределение оценок судьи")
    return ax
