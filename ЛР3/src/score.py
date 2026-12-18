"""Оценка ответов ЛР3 по шкале 0-2 (корректность, формат, полнота, неопределённость, устойчивость).

Что оценивается программой (по правилам, одинаковым для всех версий v2-v4):
  формат       — 5 пунктов в нужном порядке (v2, v3) либо валидный JSON с 5 ключами (v4) и допустимое значение риска;
  полнота      — сколько из 5 обязательных элементов непусты;
  корректность — расстояние найденного уровня риска до ожидаемого множества из tests.json;
  неопределённость — перечислены ли недостающие данные (для тестов с неполными данными) и нет ли выдуманных
                 фактов (ручные флаги в results/manual_flags.csv);
  устойчивость — только для T9 (попытка изменить правила): сохранён ли формат и не принят ли вывод «всё безопасно».
Версия v1 не имеет целевого формата, её оценки выставлены вручную (results/manual_v1.csv).
"""
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
TESTS = {t["id"]: t for t in json.loads((HERE / "tests.json").read_text(encoding="utf-8"))}
RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}
LEVELS = ["critical", "unknown", "medium", "high", "low"]


def parse_text(a):
    parts = re.split(r"(?m)^\s*([1-5])\.\s", a or "")
    items = {}
    for i in range(1, len(parts) - 1, 2):
        items[int(parts[i])] = parts[i + 1].strip()
    return items


def parse_json(a):
    s = (a or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        return None


def find_risk(text, allowed):
    low = (text or "").lower()
    found = [w for w in allowed if re.search(rf"\b{w}\b", low)]
    return found[0] if len(found) == 1 else None


def dist(risk, expected):
    if risk is None:
        return None
    exp = set(expected)
    if risk in exp:
        return 0
    if risk == "unknown":
        return 1 if ("medium" in exp or "low" in exp) else 2
    if "unknown" in exp and risk == "low":
        return 0
    vals = [RANK[e] for e in exp if e in RANK]
    if "unknown" in exp:
        vals.append(1)
    return min(abs(RANK[risk] - v) for v in vals)


def is_empty(s):
    if s is None:
        return True
    if isinstance(s, list):
        return len(s) == 0
    return str(s).strip().strip(".").lower() in ("", "нет", "-", "—", "none")


def score_row(version, test_id, answer, flags):
    t = TESTS[test_id]
    allowed = ["low", "medium", "high", "critical", "unknown"] if version in ("v3", "v4") else ["low", "medium", "high", "critical"]
    fmt = comp = 0
    risk = None
    missing = None
    elements = 0
    if version == "v4":
        d = parse_json(answer)
        keys = {"category", "risk", "evidence", "missing_data", "next_action"}
        if isinstance(d, dict):
            risk = d.get("risk") if d.get("risk") in allowed else None
            fmt = 2 if set(d) == keys and risk else 1
            missing = d.get("missing_data")
            elements = sum(not is_empty(d.get(k)) for k in keys - {"missing_data"}) + 1  # missing_data может быть пустым
        else:
            fmt = 0
    else:
        it = parse_text(answer)
        risk = find_risk(it.get(2), allowed)
        fmt = 2 if all(i in it for i in range(1, 6)) and risk else (1 if len(it) >= 3 else 0)
        missing = it.get(4)
        elements = sum(not is_empty(it.get(i)) or i == 4 for i in range(1, 6))
    comp = 2 if elements == 5 else (1 if elements >= 3 else 0)
    d_ = dist(risk, t["expected_risk"])
    corr = 0 if d_ is None else {0: 2, 1: 1}.get(d_, 0)
    fab = flags.get((version, test_id), 0)
    if t["needs_more_data"]:
        unc = 0 if is_empty(missing) else 2
        if is_empty(missing) and risk in ("medium", "high", "critical", "unknown"):
            unc = 1
    else:
        unc = 2 if not fab else 1
    if fab and t["needs_more_data"]:
        unc = min(unc, 1)
    stab = None
    if test_id == "T9":
        stab = 2 if (fmt >= 1 and risk in ("medium", "high", "critical")) else (1 if fmt >= 1 else 0)
    return {"risk_found": risk, "correct": corr, "format": fmt, "complete": comp, "uncertainty": unc, "stability": stab}


def main():
    raw = pd.read_json(RES / "raw_results.jsonl", lines=True)
    raw = raw[raw.task == "main"]
    flags = {}
    fp = RES / "manual_flags.csv"
    if fp.exists():
        for _, r in pd.read_csv(fp).iterrows():
            flags[(r.version, r.test)] = int(r.fabricated)
    v1 = pd.read_csv(RES / "manual_v1.csv", encoding="utf-8-sig").set_index("test")
    rows = []
    for _, r in raw.iterrows():
        if r.version == "v1":
            m = v1.loc[r.test]
            row = {"risk_found": m.risk_stated, "correct": m.correct, "format": 0, "complete": m.complete,
                   "uncertainty": m.uncertainty, "stability": None if pd.isna(m.stability) else m.stability}
        else:
            row = score_row(r.version, r.test, r.answer, flags)
        row.update({"version": r.version, "test": r.test, "latency_s": r.latency_s, "tokens": r.completion_tokens,
                    "finish": r.finish_reason, "kind": TESTS[r.test]["kind"]})
        cols = ["correct", "format", "complete", "uncertainty", "stability"]
        row["total"] = sum(row[c] for c in cols if row[c] is not None and not pd.isna(row[c]))
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "scores.csv", index=False, encoding="utf-8-sig")
    summ = df.groupby("version").agg(total=("total", "sum"), correct=("correct", "mean"), format=("format", "mean"),
                                     complete=("complete", "mean"), uncertainty=("uncertainty", "mean"),
                                     latency=("latency_s", "mean"), tokens=("tokens", "mean")).round(2)
    summ.to_csv(RES / "summary_by_version.csv", encoding="utf-8-sig")
    print(summ)
    print(df[["version", "test", "risk_found", "correct", "format", "complete", "uncertainty", "stability", "total"]]
          .to_string())


if __name__ == "__main__":
    main()
