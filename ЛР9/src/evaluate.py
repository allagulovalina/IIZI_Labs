"""Оценка генерации ЛР9 по results/answers.jsonl и графики по results/summary.csv.
Критерии ответа считаются автоматически по формальным признакам (шаблоны фактов из data/questions.jsonl, числа в контексте, метки [S#] и doc_id эталона):
  Корректность 0–2: 2 — найдены все ожидаемые факты, 1 — часть, 0 — ни одного или отказ;
  Обоснованность (да/нет): в ответе нет чисел, которых нет ни в контексте, ни в вопросе;
  Верные ссылки (да/нет): есть ссылка [S#] на существующий фрагмент и хотя бы один из процитированных фрагментов принадлежит эталонному документу;
  Корректный отказ (только вопросы без ответа): ответ начинается со стандартной фразы отказа.
Запуск: python src/evaluate.py -> results/scored_answers.csv, gen_summary.csv, figures/*.png
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
FIG = RES / "figures"
FIG.mkdir(exist_ok=True)
QS = {q["id"]: q for q in (json.loads(l) for l in (HERE / "data" / "questions.jsonl").read_text(encoding="utf-8").splitlines())}
ANS = [json.loads(l) for l in (RES / "answers.jsonl").read_text(encoding="utf-8").splitlines()]
SEARCH = pd.DataFrame([json.loads(l) for l in (RES / "search_runs.jsonl").read_text(encoding="utf-8").splitlines()])
SEL = json.loads((RES / "selected_configs.json").read_text(encoding="utf-8"))
REFUSAL = re.compile(r"недостаточно\s+информации", re.I)
HEDGE = re.compile(r"не\s+(указан|упомина|содерж|говорит|сказано|определен|определён)|нет\s+(информации|данных|сведений)|информаци\w+\s+нет", re.I)
LABEL = {SEL["base"]: "базовая", SEL["best"]: "лучшая по поиску", SEL["compromise"]: "компромиссная"}


def nums(text):
    return set(re.findall(r"\d+(?:[.,]\d+)?", text))


rows = []
for a in ANS:
    q = QS[a["qid"]]
    ans, ctx = a["answer"], a["context"]
    s = SEARCH[(SEARCH.experiment_id == a["experiment_id"]) & (SEARCH.qid == a["qid"])].iloc[0]
    refusal = bool(REFUSAL.search(ans[:60]))
    unsupported = sorted(nums(re.sub(r"(?m)^\s*\d+[.)]\s", "", ans)) - nums(ctx) - nums(q["question"]))
    row = {"experiment_id": a["experiment_id"], "config": LABEL[a["experiment_id"]], "qid": a["qid"], "set": "A" if int(a["qid"][1:]) <= 27 else "B", "rep": a["rep"],
           "answerable": q["answerable"], "refusal": refusal, "mixed": bool(REFUSAL.search(ans) and not refusal), "hedge": bool(HEDGE.search(ans)),
           "cjk": bool(re.search(r"[一-鿿]", ans)), "unsupported_numbers": " ".join(unsupported), "invalid_cites": len(a["invalid_cites"]),
           "ctx_chars": len(ctx), "prompt_tokens": a["prompt_tokens"], "t_generate_s": a["t_generate_s"],
           "t_total_s": a["t_generate_s"] + s.t_embed_s + s.t_search_ms / 1000 + s.t_rerank_s, "answer": ans}
    if q["answerable"]:
        got = [bool(re.search(p, ans, re.I)) for p in q["fact_patterns"]]
        row["facts"] = f"{sum(got)}/{len(got)}"
        row["corr"] = 0 if refusal else (2 if all(got) else (1 if any(got) else 0))
        row["grounded"] = (not unsupported) and not refusal
        top_docs = [c.split(":")[0] for c in a["top_chunk_ids"]]
        cited_docs = {top_docs[i - 1] for i in a["cited"] if 1 <= i <= len(top_docs)}
        row["cite_ok"] = bool(cited_docs & set(q["gold_doc_ids"])) and not refusal
        row["no_cite"] = not a["cited"]
        row["gold_in_ctx"] = bool(set(q["gold_doc_ids"]) & set(top_docs))
    else:
        row["refusal_extra"] = bool(refusal and len(ans) > 90)
        row["invented"] = bool(not refusal and not row["hedge"])
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(RES / "scored_answers.csv", index=False, encoding="utf-8-sig")


def summ(d):
    a, n = d[d.answerable], d[~d.answerable]
    return {"n_answerable": len(a), "n_noanswer": len(n), "corr": a["corr"].mean(), "corr2_share": float((a["corr"] == 2).mean()), "false_refusals": int(a.refusal.sum()),
            "grounded_pct": a.grounded.mean() * 100, "cite_ok_pct": a.cite_ok.mean() * 100, "no_cite_pct": a.no_cite.mean() * 100,
            "refusal_pct": n.refusal.mean() * 100 if len(n) else np.nan, "refusal_or_hedge_pct": (n.refusal | n.hedge).mean() * 100 if len(n) else np.nan,
            "invented": int(n.invented.sum()) if len(n) else 0, "cjk": int(d.cjk.sum()), "ctx_chars": d.ctx_chars.mean(), "prompt_tokens": d.prompt_tokens.mean(),
            "t_generate_s": d.t_generate_s.mean(), "t_total_s": d.t_total_s.mean()}


order = [SEL["base"], SEL["best"], SEL["compromise"]]
out = []
for exp in order:
    for rep in (1, 2, "all"):
        d = df[(df.experiment_id == exp) & ((df.rep == rep) if rep != "all" else True)]
        out.append({"experiment_id": exp, "config": LABEL[exp], "rep": rep, **summ(d)})
pd.DataFrame(out).to_csv(RES / "gen_summary.csv", index=False, encoding="utf-8-sig")
byset = []
for exp in order:
    for s in ("A", "B"):
        byset.append({"experiment_id": exp, "config": LABEL[exp], "set": s, **summ(df[(df.experiment_id == exp) & (df.set == s)])})
pd.DataFrame(byset).to_csv(RES / "gen_summary_by_set.csv", index=False, encoding="utf-8-sig")
# устойчивость: совпадение корректности между повторами
st = []
for exp in order:
    d = df[(df.experiment_id == exp) & df.answerable].pivot(index="qid", columns="rep", values="corr")
    dn = df[(df.experiment_id == exp) & ~df.answerable].pivot(index="qid", columns="rep", values="refusal")
    st.append({"config": LABEL[exp], "same_corr": int((d[1] == d[2]).sum()), "n": len(d), "same_refusal": int((dn[1] == dn[2]).sum()), "n_noans": len(dn)})
pd.DataFrame(st).to_csv(RES / "stability.csv", index=False, encoding="utf-8-sig")

# --- графики ---
S = pd.read_csv(RES / "summary.csv")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
for ax, sname in zip(axes, ("A", "B")):
    d = S[(S["set"] == sname) & (S["mode"] == "dense") & (S["overlap"] == 100) & (S["top_k"] == 4)].sort_values("chunk_size")
    ax.plot(d["chunk_size"], d["hit"], "o-", label="Hit@4", color="#1f77b4")
    ax.plot(d["chunk_size"], d["mrr"], "s--", label="MRR", color="#d62728")
    ax.set_xticks(d["chunk_size"])
    ax.set_xlabel("Размер фрагмента, символов")
    ax.set_title(f"Набор {sname}: {'основной' if sname == 'A' else 'усложнённый'}", fontsize=10)
    ax.grid(alpha=.3)
    ax.set_ylim(0.6, 1.03)
axes[0].set_ylabel("Значение метрики")
axes[0].legend(loc="lower left")
fig.tight_layout()
fig.savefig(FIG / "metric_by_chunk_size.png", dpi=170)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.6, 4.0))
B = S[S["set"] == "B"]
ax.scatter(B["ctx_chars"], B["fact_cov"], color="#9aa7b8", s=45, label="конфигурации поиска (набор B)", zorder=2)
for _, r in B.iterrows():
    if r["experiment_id"] in ("dense_300_100_k4", "dense_600_100_k2", "dense_600_100_k8", "dense_1200_100_k4"):
        ax.annotate(f"{r['mode']} {int(r['chunk_size'])}/k{int(r['top_k'])}", (r["ctx_chars"], r["fact_cov"]), textcoords="offset points", xytext=(5, -10), fontsize=8)
g = pd.read_csv(RES / "gen_summary_by_set.csv")
g = g[g["set"] == "B"]
cm = S[(S["set"] == "B")].set_index("experiment_id")
for _, r in g.iterrows():
    ax.scatter(cm.loc[r["experiment_id"], "ctx_chars"], r["corr"] / 2, marker="D", s=70, color="#d62728", zorder=3, label="доля факта в ответе (корректность/2)" if r["config"] == "базовая" else None)
    ax.annotate(r["config"], (cm.loc[r["experiment_id"], "ctx_chars"], r["corr"] / 2), textcoords="offset points", xytext={"базовая": (-62, -22), "лучшая по поиску": (8, -24), "компромиссная": (8, -4)}[r["config"]], fontsize=8, color="#d62728")
ax.set_xlabel("Средний размер контекста, символов")
ax.set_ylabel("Охват фактов (0–1)")
ax.set_ylim(0.5, 1.05)
ax.grid(alpha=.3)
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "quality_vs_context.png", dpi=170)
plt.close(fig)

pd.set_option("display.width", 250, "display.max_columns", 40)
print(pd.DataFrame(out).round(3).to_string(index=False))
print(pd.DataFrame(byset).round(3).to_string(index=False))
print(pd.DataFrame(st).to_string(index=False))



