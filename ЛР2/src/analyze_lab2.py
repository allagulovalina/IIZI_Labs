"""Автоматический анализ результатов ЛР2 -> results/*.csv и графики."""
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import FINAL_EVENTS

RES = Path(__file__).resolve().parents[1] / "results"
df = pd.read_json(RES / "raw_results.jsonl", lines=True)
df["temperature"] = df.params.map(lambda p: p.get("temperature"))
df["top_p"] = df.params.map(lambda p: p.get("top_p"))
df["max_tokens"] = df.params.map(lambda p: p.get("max_tokens"))


def words(t):
    return len(re.findall(r"\w+", t or ""))


def items(t):
    """Пункты списка (нумерованные или маркированные)."""
    return re.findall(r"^\s*(?:\d+[.)]|[-*•])\s+(.*)$", t or "", flags=re.M)


def names(t):
    """Названия сервисов из ответа: первый «жирный» фрагмент или текст до тире/двоеточия."""
    out = []
    for it in items(t):
        m = re.search(r"\*\*(.+?)\*\*", it) or re.match(r"[«\"]?([^:—–\-«»\"]+)", it)
        if m:
            out.append(re.sub(r"[^\w]+", "", m.group(1)).lower())
    return out


# ---------- этап 2: system prompt ----------
rows = []
for _, r in df[df.experiment == "system_prompt"].iterrows():
    a = r.answer or ""
    low = a.lower()
    n_it = len(items(a))
    row = {"system_id": r.system_id, "repeat": r["repeat"], "latency_s": r.latency_s, "tokens": r.completion_tokens,
           "finish": r.finish_reason, "words": words(a), "items": n_it}
    top = re.findall(r"^\s*\d+[.)]\s", a, flags=re.M)
    row["top_items"] = len(top)
    row["max5_items"] = 0 < len(top) <= 5
    row["risk_and_action_in_each"] = bool(items(a)) and all(("риск" in i.lower() and "действ" in i.lower()
                                                            or "рекоменд" in i.lower()) for i in items(a))
    pos = [low.find(w) for w in ("факты", "гипотез", "действия")]
    row["facts_hyp_actions_order"] = all(p >= 0 for p in pos) and pos == sorted(pos)
    rows.append(row)
sysdf = pd.DataFrame(rows)
sysdf.to_csv(RES / "system_prompt_checks.csv", index=False, encoding="utf-8-sig")

def mixed_script(t):
    """Слова, в которых смешаны кириллица и латиница (признак искажённого текста)."""
    return [w for w in re.findall(r"\w+", t or "") if re.search("[а-яё]", w, re.I) and re.search("[a-z]", w, re.I)]


# ---------- этап 3 и доп. задания: разнообразие ----------
per_run = []
for _, r in df[df.experiment.isin(["temperature", "top_p", "seed"])].iterrows():
    first = df[(df.experiment == r.experiment) & (df.params.astype(str) == str(r.params)) & (df["repeat"] == 1)].answer.iloc[0]
    per_run.append({"experiment": r.experiment, "temperature": r.temperature, "top_p": r.top_p,
                    "repeat": r["repeat"], "latency_s": r.latency_s, "tokens": r.completion_tokens,
                    "items": len(items(r.answer)), "same_as_repeat1": r.answer == first,
                    "mixed_script_words": len(mixed_script(r.answer))})
pd.DataFrame(per_run).to_csv(RES / "per_run_diversity.csv", index=False, encoding="utf-8-sig")
div_rows = []
for exp, keys in (("temperature", ["temperature"]), ("top_p", ["top_p"]), ("seed", [])):
    sub = df[df.experiment == exp]
    groups = sub.groupby(keys) if keys else [("seed=42", sub)]
    for g, s in groups:
        ans = list(s.answer.fillna(""))
        nm = [tuple(names(a)) for a in ans]
        allnames = [x for n in nm for x in n]
        div_rows.append({"experiment": exp, "value": g if not isinstance(g, tuple) else g[0], "runs": len(s),
                         "unique_texts": len(set(ans)), "unique_name_lists": len(set(nm)),
                         "distinct_names": len(set(allnames)), "names_total": len(allnames),
                         "items_per_answer": round(sum(len(items(a)) for a in ans) / len(ans), 1),
                         "avg_latency_s": round(s.latency_s.mean(), 1), "avg_tokens": round(s.completion_tokens.mean(), 1),
                         "finish_length": int((s.finish_reason == "length").sum())})
pd.DataFrame(div_rows).to_csv(RES / "diversity.csv", index=False, encoding="utf-8-sig")

# ---------- этап 4: длина ----------
STAGES = {"ingestion": ["ingestion"], "chunking": ["chunking", "чанк"], "embeddings": ["embedding", "эмбеддинг"],
          "vector database": ["vector", "векторн"], "retrieval": ["retrieval", "извлечени"],
          "prompt construction": ["prompt", "промпт"], "generation": ["generation", "генерац"]}
len_rows = []
for _, r in df[df.experiment == "length"].sort_values("max_tokens").iterrows():
    low = (r.answer or "").lower()
    cov = [k for k, kws in STAGES.items() if any(w in low for w in kws)]
    len_rows.append({"max_tokens": r.max_tokens, "tokens": r.completion_tokens, "finish": r.finish_reason,
                     "latency_s": r.latency_s, "words": words(r.answer), "stages_mentioned": len(cov),
                     "stages": ", ".join(cov), "mentions_errors": low.count("ошибк")})
pd.DataFrame(len_rows).to_csv(RES / "length_checks.csv", index=False, encoding="utf-8-sig")

# ---------- этап 5: итоговая конфигурация ----------
fin_rows = []
for _, r in df[df.experiment.isin(["final_config", "final_config_v2"])].iterrows():
    a = r.answer or ""
    ev = FINAL_EVENTS[int(r.prompt_id) - 1]
    secs = [m.start() for m in (re.search(w, a) for w in ("Факты", "Гипотезы", "Действия")) if m]
    parts = re.split(r"(?:^|\n)\W*(?:Факты|Гипотезы|Действия)\W*\n", a)
    per_sec = [len(items(p)) for p in parts[1:]] if len(parts) > 1 else []
    nums_ans = set(re.findall(r"\d[\d.:]*\d|\d", a)) - set(re.findall(r"\d[\d.:]*\d|\d", ev))
    fin_rows.append({"version": "v2" if r.experiment == "final_config_v2" else "v1", "event": r.prompt_id, "repeat": r["repeat"], "latency_s": r.latency_s, "tokens": r.completion_tokens,
                     "finish": r.finish_reason, "three_sections": len(secs) == 3 and secs == sorted(secs),
                     "max3_per_section": bool(per_sec) and max(per_sec) <= 3,
                     "numbers_not_in_event": ",".join(sorted(nums_ans)), "words": words(a)})
pd.DataFrame(fin_rows).to_csv(RES / "final_config_checks.csv", index=False, encoding="utf-8-sig")

# ---------- график: разнообразие по температуре ----------
d = pd.DataFrame(div_rows)
t = d[d.experiment == "temperature"]
if len(t):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].bar(t.value.astype(float).round(1).astype(str), t.distinct_names, color="#2b6cb0")
    ax[0].set_title("Различных названий из 25 (5 повторов × 5)")
    ax[0].set_xlabel("temperature")
    ax[1].bar(t.value.astype(float).round(1).astype(str), t.unique_texts, color="#dd6b20")
    ax[1].set_title("Различных текстов ответа из 5")
    ax[1].set_xlabel("temperature")
    for a in ax:
        a.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RES / "chart_temperature.png", dpi=170)
    plt.close()

print(pd.DataFrame(div_rows).to_string())
print(sysdf.to_string())
print(pd.DataFrame(len_rows).to_string())
print(pd.DataFrame(fin_rows).to_string())


