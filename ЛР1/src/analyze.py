"""Сводные таблицы и графики ЛР1 из results/raw_results.jsonl, auto_checks.csv и scores.csv."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from prompts import PROMPTS

RES = Path(__file__).resolve().parents[1] / "results"
CRIT = ["correct", "complete", "instruction", "useful"]
LABEL = {"qwen2.5-3b-instruct": "Qwen2.5-3B", "llama-3.2-3b-instruct": "Llama-3.2-3B"}


def wc(t):
    return len(re.findall(r"\w+", t)) if isinstance(t, str) else None


def main():
    raw = pd.read_json(RES / "raw_results.jsonl", lines=True)
    main_df = raw[raw.run_type == "main"].copy()
    main_df["words"] = main_df.answer.map(wc)
    sc = pd.read_csv(RES / "scores.csv", encoding="utf-8-sig")
    sc["total"] = sc[CRIT].sum(axis=1)
    m = main_df.merge(sc, on=["model", "prompt_id"])
    m.to_csv(RES / "merged_main.csv", index=False, encoding="utf-8-sig")

    summary = m.groupby("model").agg(
        avg_score=("total", "mean"), sum_score=("total", "sum"), avg_latency=("latency", "mean"),
        median_latency=("latency", "median"), errors=("error", lambda s: s.notna().sum()),
        avg_words=("words", "mean"), avg_tokens=("completion_tokens", "mean"),
        truncated=("finish_reason", lambda s: (s == "length").sum())).round(2)
    summary.to_csv(RES / "summary_by_model.csv", encoding="utf-8-sig")
    print(summary)

    per = m.pivot_table(index="prompt_id", columns="model", values=["total", "latency"])
    per.to_csv(RES / "per_prompt.csv", encoding="utf-8-sig")

    crit = m.groupby("model")[CRIT].mean().round(2)
    crit.to_csv(RES / "criteria_by_model.csv", encoding="utf-8-sig")
    print(crit)

    # графики
    models = list(summary.index)
    ids = [p["id"] for p in PROMPTS]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    w = 0.38
    for k, mod in enumerate(models):
        s = m[m.model == mod].set_index("prompt_id").reindex(ids)
        ax[0].bar([i + (k - 0.5) * w for i in range(len(ids))], s["total"], w, label=LABEL.get(mod, mod))
        ax[1].bar([i + (k - 0.5) * w for i in range(len(ids))], s["latency"], w, label=LABEL.get(mod, mod))
    for a, t, yl in zip(ax, ["Итоговый балл по запросам (0–8)", "Задержка по запросам, с"], ["балл", "секунды"]):
        a.set_xticks(range(len(ids)))
        a.set_xticklabels(ids)
        a.set_xlabel("№ запроса")
        a.set_ylabel(yl)
        a.set_title(t)
        a.legend()
        a.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RES / "chart_scores_latency.png", dpi=170)
    plt.close()


if __name__ == "__main__":
    main()
