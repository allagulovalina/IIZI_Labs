"""Оценка качества, сводные таблицы и графики ЛР6 -> results/raw_results.csv, summary.csv, repeats.csv, conc.csv, cost.json, chart_*.png."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import metrics  # noqa: E402

RES = HERE / "results"
CASES = {c["id"]: c for c in json.loads((HERE / "data" / "test_cases.json").read_text(encoding="utf-8"))}
TYPES = {"classification": "Классификация", "extraction": "Извлечение", "analysis": "Анализ", "code": "Код"}
COL = {"local": "#2a6f97", "cloud": "#e07a1f"}
NAME = {"local": "Локальная (Qwen2.5-3B)", "cloud": "Облачная (GigaChat-2)"}

# Тариф (см. отчёт): GigaChat 2 Lite, 65 руб. за 1 млн токенов; входные и выходные токены в источнике не разделены.
PRICE_PER_1M_RUB = 65.0
# Допущения для локальной эксплуатации (не измерялись): мощность CPU под нагрузкой и цена электроэнергии.
LOCAL_POWER_KW = 0.065      # TDP Intel Core i3-8100 по паспорту
ELECTRICITY_RUB_KWH = 6.0   # допущение

rows = [json.loads(l) for l in (RES / "raw_results.jsonl").read_text(encoding="utf-8").splitlines()]
rec = pd.DataFrame([r for r in rows if r["stage"] in ("main", "repeat")])
rec["params"] = rec["params"].map(json.dumps)
sc = [metrics.score(CASES[r.test_id], r.text) if not r.error else (0, "ошибка вызова") for r in rec.itertuples()]
rec["score"] = [s[0] for s in sc]
rec["score_note"] = [s[1] for s in sc]
rec.drop(columns=["text"]).to_csv(RES / "raw_results.csv", index=False, encoding="utf-8-sig")
rec[["key", "backend", "test_id", "run", "text", "score", "score_note"]].to_csv(RES / "answers.csv", index=False, encoding="utf-8-sig")

main = rec[rec.stage == "main"]
out = []
for be in ("local", "cloud"):
    d = main[main.backend == be]
    ok = d[d.error.isna()]
    r = {"backend": be, "n": len(d), "errors": int(d.error.notna().sum()), "mean_score": d.score.mean(), "share_correct": (d.score == 2).mean(),
         "lat_mean": ok.latency_s.mean(), "lat_median": ok.latency_s.median(), "lat_p95": ok.latency_s.quantile(0.95),
         "ttft_mean": ok.ttft_s.mean(), "prompt_tokens": int(ok.prompt_tokens.sum()), "completion_tokens": int(ok.completion_tokens.sum()),
         "overall_tps": ok.completion_tokens.sum() / ok.latency_s.sum(),
         "chunks_mean": ok.n_chunks.mean()}
    for t, lab in TYPES.items():
        r[f"score_{t}"] = d[d.type == t].score.mean()
    long = ok[ok.completion_tokens >= 20]
    r["gen_tps_long"] = long.tokens_per_s.mean() if be == "local" else np.nan
    r["overall_tps_long"] = (long.completion_tokens.sum() / long.latency_s.sum()) if len(long) else np.nan
    out.append(r)
summ = pd.DataFrame(out)
summ.to_csv(RES / "summary.csv", index=False, encoding="utf-8-sig")

# повторы: для 5 тестов 4 запуска (основной + 3 повтора)
rep = rec[rec.test_id.isin(rec[rec.stage == "repeat"].test_id.unique())]
rr = []
for (be, tid), g in rep.groupby(["backend", "test_id"]):
    g = g.sort_values("run")
    rr.append({"backend": be, "test_id": tid, "n": len(g), "lat_mean": g.latency_s.mean(), "lat_std": g.latency_s.std(ddof=1),
               "lat_min": g.latency_s.min(), "lat_max": g.latency_s.max(), "ttft_run1": g.ttft_s.iloc[0], "ttft_rep_mean": g.ttft_s.iloc[1:].mean(),
               "scores": " ".join(map(str, g.score)), "same_text": g.text.nunique() == 1})
pd.DataFrame(rr).to_csv(RES / "repeats.csv", index=False, encoding="utf-8-sig")

cc = pd.DataFrame([r for r in rows if r["stage"] == "conc"])
cc["req_per_min"] = cc.ok / cc.wall_s * 60
cc["tokens_per_s_total"] = cc.completion_tokens / cc.wall_s
cc["lat_mean"] = cc.latencies.map(lambda x: float(np.mean(x)) if len(x) else np.nan)
cc.drop(columns=["latencies", "errors"]).assign(n_errors=cc.errors.map(len)).to_csv(RES / "conc.csv", index=False, encoding="utf-8-sig")

# стоимость
c = summ[summ.backend == "cloud"].iloc[0]
tok_total = c.prompt_tokens + c.completion_tokens
cost_test = tok_total / 1e6 * PRICE_PER_1M_RUB
per_req_tokens = tok_total / c.n
loc = summ[summ.backend == "local"].iloc[0]
local_per_req = loc.lat_mean / 3600 * LOCAL_POWER_KW * ELECTRICITY_RUB_KWH
cost = {"price_per_1m_rub": PRICE_PER_1M_RUB, "cloud_tokens_total_20": int(tok_total), "cloud_cost_test_rub": cost_test,
        "tokens_per_request": per_req_tokens, "cloud_cost_1000_rub": per_req_tokens * 1000 / 1e6 * PRICE_PER_1M_RUB,
        "cloud_cost_100000_rub": per_req_tokens * 100000 / 1e6 * PRICE_PER_1M_RUB,
        "local_power_kw": LOCAL_POWER_KW, "electricity_rub_kwh": ELECTRICITY_RUB_KWH,
        "local_energy_cost_1000_rub": local_per_req * 1000, "local_energy_cost_100000_rub": local_per_req * 100000,
        "freemium_lite_tokens": 250_000_000, "requests_in_freemium": 250_000_000 / per_req_tokens}
(RES / "cost.json").write_text(json.dumps(cost, ensure_ascii=False, indent=1), encoding="utf-8")

# графики
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
x = np.arange(len(TYPES))
for k, be in enumerate(("local", "cloud")):
    r = summ[summ.backend == be].iloc[0]
    v = [r[f"score_{t}"] for t in TYPES]
    bars = ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=COL[be], label=NAME[be])
    for b, val in zip(bars, v):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.03, f"{val:.1f}".replace(".", ","), ha="center", fontsize=8)
ax.set_xticks(x, list(TYPES.values()))
ax.set_ylim(0, 2.3)
ax.set_ylabel("Средняя оценка, 0–2")
ax.legend(frameon=False, loc="lower left", fontsize=8)
ax.set_title("Качество по типам заданий (по 5 тестов каждого типа)", fontsize=10)
fig.tight_layout(); fig.savefig(RES / "chart_quality.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
data, labs = [], []
for be in ("local", "cloud"):
    d = rec[(rec.backend == be) & rec.error.isna()]
    data.append(d.latency_s.values); labs.append(NAME[be])
bp = ax.boxplot(data, vert=False, tick_labels=labs, patch_artist=True, widths=0.5)
for patch, be in zip(bp["boxes"], ("local", "cloud")):
    patch.set_facecolor(COL[be]); patch.set_alpha(0.7)
for k, (d, be) in enumerate(zip(data, ("local", "cloud")), 1):
    ax.scatter(d, np.random.default_rng(1).normal(k, 0.06, len(d)), s=8, color="#333", alpha=0.5, zorder=3)
ax.set_xscale("log")
ax.set_xlabel("Полная задержка, с (логарифмическая шкала)")
ax.set_title("Распределение полной задержки (все запросы основного прогона и повторов)", fontsize=10)
fig.tight_layout(); fig.savefig(RES / "chart_latency.png"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), dpi=200)
ax = axs[0]
vals = [summ[summ.backend == be].iloc[0].overall_tps_long for be in ("local", "cloud")]
bars = ax.bar([0, 1], vals, color=[COL["local"], COL["cloud"]])
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.02, f"{v:.1f}".replace(".", ","), ha="center", fontsize=8)
ax.set_xticks([0, 1], ["Локальная", "Облачная"]); ax.set_ylabel("токенов/с (ответы ≥ 20 токенов)")
ax.set_title("Скорость выдачи", fontsize=10)
ax = axs[1]
for be in ("local", "cloud"):
    d = cc[cc.backend == be]
    ax.plot(d.parallel, d.req_per_min, marker="o", color=COL[be], label=NAME[be].split(" ")[0])
ax.set_xticks([1, 2, 4]); ax.set_xlabel("Параллельных запросов"); ax.set_ylabel("запросов/мин")
ax.set_title("Пропускная способность", fontsize=10); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(RES / "chart_speed.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=200)
pts = {"local": (cost["local_energy_cost_1000_rub"], loc.mean_score), "cloud": (cost["cloud_cost_1000_rub"], c.mean_score)}
for be, (xv, yv) in pts.items():
    ax.scatter(xv, yv, s=140, color=COL[be], zorder=3)
    ax.annotate(f"{NAME[be]}\n{xv:.2f} руб. / 1000 запросов, оценка {yv:.2f}".replace(".", ","), (xv, yv), textcoords="offset points",
                xytext=(8, -26 if be == "local" else 10), fontsize=8)
ax.set_xlim(0, max(v[0] for v in pts.values()) * 1.9); ax.set_ylim(0, 2.1)
ax.set_xlabel("Стоимость 1000 запросов, руб. (облако — по тарифу; локально — только электроэнергия по допущениям)")
ax.set_ylabel("Средняя оценка, 0–2")
ax.set_title("Стоимость и качество", fontsize=10)
fig.tight_layout(); fig.savefig(RES / "chart_cost_quality.png"); plt.close(fig)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
print(summ.T)
print(pd.DataFrame(rr)); print(cc.drop(columns=["latencies", "errors"])); print(json.dumps(cost, indent=1))
