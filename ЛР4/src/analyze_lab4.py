"""Метрики ЛР4 -> results/*.csv.

Правила подсчёта: положительный класс — suspicious. Ответ с нераспарсенным JSON/недопустимой меткой (parse_error)
не исключается: он считается неверным; для положительных примеров — пропуском (FN), для отрицательных — ошибкой,
не являющейся ни FP, ни TN.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import MODELS, SAMPLE_IDS

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
tests = pd.read_csv(HERE / "tests.csv", encoding="utf-8")
raw = pd.read_json(RES / "raw_results.jsonl", lines=True)


def parse(raw_text):
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw_text or "").strip())
    try:
        d = json.loads(s)
        lab = d.get("label")
        return (lab if lab in ("normal", "suspicious") else "parse_error"), d.get("confidence"), d.get("reason")
    except Exception:
        return "parse_error", None, None


def metrics(y, p):
    y, p = np.array(y), np.array(p)
    tp = int(((y == "suspicious") & (p == "suspicious")).sum())
    tn = int(((y == "normal") & (p == "normal")).sum())
    fp = int(((y == "normal") & (p == "suspicious")).sum())
    fn = int(((y == "suspicious") & (p == "normal")).sum())
    pe_pos = int(((y == "suspicious") & (p == "parse_error")).sum())
    pe_neg = int(((y == "normal") & (p == "parse_error")).sum())
    fn_all = fn + pe_pos
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn_all) if tp + fn_all else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn, "parse_error_pos": pe_pos, "parse_error_neg": pe_neg,
            "accuracy": (tp + tn) / len(y), "precision": prec, "recall": rec, "f1": f1}


main = raw[raw.stage == "main"].copy()
parsed = main.raw.map(parse)
main["pred"] = [x[0] for x in parsed]
main["confidence"] = [x[1] for x in parsed]
main["reason"] = [x[2] for x in parsed]
main = main.merge(tests.rename(columns={"id": "test_id"}), on="test_id")
main["correct"] = main.pred == main.expected_label
main.drop(columns=["params"]).to_csv(RES / "main_predictions.csv", index=False, encoding="utf-8-sig")

rows, boot = [], []
rng = np.random.default_rng(42)
for m in MODELS:
    d = main[main.model == m]
    r = metrics(d.expected_label, d.pred)
    r.update({"model": m, "format_compliance": float((d.pred != "parse_error").mean()),
              "latency_mean": d.latency_s.mean(), "latency_median": d.latency_s.median(),
              "latency_p95": d.latency_s.quantile(0.95), "prompt_tokens": int(d.prompt_tokens.sum()),
              "completion_tokens": int(d.completion_tokens.sum()),
              "mean_confidence": pd.to_numeric(d.confidence, errors="coerce").mean()})
    for g, k in (("easy", "easy"), ("medium+hard", None), ("boundary", "boundary")):
        sub = d[d.difficulty == "easy"] if g == "easy" else (d[d.difficulty.isin(["medium", "hard"])] if k is None else d[d.difficulty == "boundary"])
        r[f"acc_{g}"] = sub.correct.mean()
    wrong_conf = pd.to_numeric(d[~d.correct].confidence, errors="coerce")
    r["wrong_with_conf_ge_0.8"] = int((wrong_conf >= 0.8).sum())
    r["errors"] = int((~d.correct).sum())
    rows.append(r)
    # bootstrap 95% ДИ для Accuracy и F1 (2000 повторных выборок, seed 42)
    accs, f1s = [], []
    idx = np.arange(len(d))
    for _ in range(2000):
        s = d.iloc[rng.choice(idx, len(idx))]
        mm = metrics(s.expected_label, s.pred)
        accs.append(mm["accuracy"]); f1s.append(mm["f1"])
    boot.append({"model": m, "acc_lo": np.percentile(accs, 2.5), "acc_hi": np.percentile(accs, 97.5),
                 "f1_lo": np.percentile(f1s, 2.5), "f1_hi": np.percentile(f1s, 97.5)})
pd.DataFrame(rows).to_csv(RES / "metrics.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(boot).to_csv(RES / "bootstrap_ci.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(rows).T)
print(pd.DataFrame(boot))

# ---- повторные прогоны ----
rep = raw[raw.stage == "repeat"].copy()
if len(rep):
    rep["pred"] = rep.raw.map(lambda x: parse(x)[0])
    out = []
    for (m, i), g in rep.groupby(["model", "test_id"]):
        first = main[(main.model == m) & (main.test_id == i)].iloc[0]
        labels = [first.pred] + list(g.sort_values("repeat").pred)
        out.append({"model": m, "test_id": i, "expected": first.expected_label, "labels": " ".join(labels),
                    "distinct_labels": len(set(labels)), "correct_runs": sum(l == first.expected_label for l in labels),
                    "runs": len(labels), "format_ok": int((g.pred != "parse_error").sum()) + int(first.pred != "parse_error")})
    pd.DataFrame(out).to_csv(RES / "repeats.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(out))

# ---- judge vs manual ----
jr = raw[raw.stage == "judge"].copy()
mp = RES / "manual_scores.csv"
if len(jr) and mp.exists():
    crit = ["factual_correctness", "completeness", "instruction_following", "relevance"]

    def pj(t):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", (t or "").strip())
        m_ = re.search(r"\{.*\}", s, flags=re.S)
        try:
            return json.loads(m_.group(0))
        except Exception:
            return None
    recs = []
    for _, r in jr.iterrows():
        d = pj(r.raw)
        rec = {"judge": r.model, "model": r.judged_model, "test_id": r.test_id, "json_ok": d is not None}
        for c in crit:
            rec[c] = d.get(c) if d else None
        rec["justification"] = d.get("justification") if d else None
        recs.append(rec)
    j = pd.DataFrame(recs)
    man = pd.read_csv(mp, encoding="utf-8-sig")
    mm = man.rename(columns={"correctness": "factual_correctness", "instruction": "instruction_following"})
    both = j.merge(mm, on=["model", "test_id"], suffixes=("_judge", "_manual"))
    both.to_csv(RES / "judge_vs_manual.csv", index=False, encoding="utf-8-sig")
    summ = []
    for c in crit:
        a, b = pd.to_numeric(both[f"{c}_judge"], errors="coerce"), both[f"{c}_manual"]
        ok = a.notna()
        summ.append({"criterion": c, "exact_agreement": float((a[ok] == b[ok]).mean()), "mean_abs_diff": float((a[ok] - b[ok]).abs().mean()),
                     "judge_mean": float(a[ok].mean()), "manual_mean": float(b[ok].mean()), "n": int(ok.sum())})
    tj = both[[f"{c}_judge" for c in crit]].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    tm = both[[f"{c}_manual" for c in crit]].sum(axis=1)
    summ.append({"criterion": "total(0-8)", "exact_agreement": float((tj == tm).mean()), "mean_abs_diff": float((tj - tm).abs().mean()),
                 "judge_mean": float(tj.mean()), "manual_mean": float(tm.mean()), "n": len(both),
                 "spearman": float(tj.rank().corr(tm.rank()))})
    pd.DataFrame(summ).to_csv(RES / "judge_agreement.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summ))
