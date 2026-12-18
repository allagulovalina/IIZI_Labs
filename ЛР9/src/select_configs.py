"""Выбор трёх конфигураций для проверки генерации по формальному правилу (на ответимых вопросах обоих наборов вместе) -> results/selected_configs.json.
Правило (зафиксировано в коде):
  базовая — base_dense_600_100_k4 (по методическим указаниям);
  лучшая по поиску — максимум по (охват фактов в контексте, MRR, Recall, меньший контекст);
  компромиссная — среди конфигураций без нейронного переранжирования, кроме базовой и лучшей, с охватом фактов и MRR не ниже базовых более чем на 0,05, — минимальный средний контекст.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
runs = pd.DataFrame([json.loads(l) for l in (HERE / "results" / "search_runs.jsonl").read_text(encoding="utf-8").splitlines()])
a = runs[runs.answerable]
g = a.groupby("experiment_id").agg(fact_cov=("fact_cov", "mean"), mrr=("rr", "mean"), recall=("recall", "mean"), hit=("hit", "mean"), ctx=("context_chars", "mean"),
                                   t_rerank=("t_rerank_s", "mean")).reset_index()
base = g[g.experiment_id == "base_dense_600_100_k4"].iloc[0]
best = g.sort_values(["fact_cov", "mrr", "recall", "ctx"], ascending=[False, False, False, True]).iloc[0]
pool = g[(~g.experiment_id.str.startswith("rerank")) & (~g.experiment_id.isin([base.experiment_id, best.experiment_id])) &
         (g.fact_cov >= base.fact_cov - 0.05) & (g.mrr >= base.mrr - 0.05)]
comp = pool.sort_values("ctx").iloc[0]
sel = {"base": base.experiment_id, "best": best.experiment_id, "compromise": comp.experiment_id,
       "combined_metrics": g.round(4).to_dict("records")}
(HERE / "results" / "selected_configs.json").write_text(json.dumps(sel, ensure_ascii=False, indent=1), encoding="utf-8")
print(g.round(3).to_string(index=False))
print({k: sel[k] for k in ("base", "best", "compromise")})
