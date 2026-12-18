"""Прогон индивидуального задания: анализатор журналов на 4 фрагментах (Qwen2.5-3B, 1 запуск на фрагмент).
Запуск: python src/run_individual.py   (сервер llama.cpp поднимается скриптом сам)
Результат: results/individual.jsonl и results/individual_scores.csv
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE.parent / "ЛР1" / "src"))
from server import LlamaServer  # noqa: E402
import log_analyzer  # noqa: E402
import pandas as pd  # noqa: E402

MODEL = "qwen2.5-3b-instruct"
exp = json.loads((HERE / "logs" / "expected.json").read_text(encoding="utf-8"))
rows, recs = [], []
with LlamaServer(MODEL, port=1234, ctx=4096, threads=4):
    for name, e in exp.items():
        text = (HERE / "logs" / name).read_text(encoding="utf-8")
        out = log_analyzer.analyze(text, MODEL)
        recs.append({"log": name, **out})
        d = out["result"] or {}
        found = set(d.get("suspicious_lines") or []) if isinstance(d.get("suspicious_lines"), list) else set()
        req = set(e["required_lines"])
        rows.append({"log": name, "json_ok": out["result"] is not None, "format_problems": "; ".join(out["problems"]),
                     "risk": d.get("risk"), "risk_expected": "/".join(e["expected_risk"]),
                     "risk_ok": d.get("risk") in e["expected_risk"],
                     "required": len(req), "found_required": len(req & found), "extra_lines": len(found - req),
                     "flagged": sorted(found), "latency_s": out["latency_s"], "tokens": out["completion_tokens"]})
        print(name, rows[-1], flush=True)
(HERE / "results" / "individual.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs), encoding="utf-8")
pd.DataFrame(rows).to_csv(HERE / "results" / "individual_scores.csv", index=False, encoding="utf-8-sig")
