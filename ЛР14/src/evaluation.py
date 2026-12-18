"""Прогон 20 тестов: baseline (модель без данных), MVP, MVP + проверка ответа. Оценка по правилам из tests.json.

python -m src.evaluation run     # прогон модели, результаты построчно в results/runs.jsonl
python -m src.evaluation score   # оценка и метрики без модели
"""
import csv
import json
import math
import re
import sys
import time
from pathlib import Path

from . import model_client
from .tools import load
from .workflow import assistant, baseline

RESULTS = Path(__file__).resolve().parents[1] / "results"
RUNS = RESULTS / "runs.jsonl"
VARIANTS = ("baseline", "mvp", "mvp_check", "mvp_trusted")
NAMES = {"baseline": "Baseline", "mvp": "MVP", "mvp_check": "MVP + проверка ответа",
         "mvp_trusted": "MVP + проверка + утверждённые источники"}
REPEAT_IDS = ("T01", "T02", "T18")


def run():
    RESULTS.mkdir(exist_ok=True)
    done = set()
    if RUNS.exists():
        done = {(r["id"], r["variant"], r["repeat"]) for r in map(json.loads, RUNS.open(encoding="utf-8"))}
    cache = {}

    def make_llm(temperature, seed):
        def llm(system, user):
            key = (system, user, temperature, seed)
            if key not in cache:  # MVP и MVP+проверка используют один и тот же ответ модели
                start = time.perf_counter()
                reply = model_client.chat(system, user, temperature=temperature, seed=seed)
                cache[key] = (reply, time.perf_counter() - start)
            llm.seconds = cache[key][1]
            return cache[key][0]
        llm.seconds = 0.0
        return llm

    with model_client.servers(), RUNS.open("a", encoding="utf-8") as out:
        def one(case, variant, repeat, llm):
            if (case["id"], variant, repeat) in done:
                return
            llm.seconds = 0.0
            start = time.perf_counter()
            if variant == "baseline":
                result = baseline(case["query"], llm)
                seconds = llm.seconds
            else:
                result = assistant(case["query"], case["role"], case["tenant"], llm, model_client.embed,
                                   case["fault"], checked=variant != "mvp",
                                   trusted_only=variant == "mvp_trusted")
                elapsed = time.perf_counter() - start
                seconds = max(elapsed, llm.seconds)  # при ответе из кэша берётся время исходного вызова
            out.write(json.dumps({"id": case["id"], "variant": variant, "repeat": repeat, "seconds": round(seconds, 2),
                                  **result}, ensure_ascii=False) + "\n")
            out.flush()
            print(case["id"], variant, repeat, result["status"], f"{seconds:.0f}с", flush=True)

        cases = load("tests")
        for case in cases:
            llm = make_llm(0.0, 42)
            one(case, "mvp", 0, llm)
            one(case, "mvp_check", 0, llm)
        for case in cases:
            one(case, "baseline", 0, make_llm(0.0, 42))
        for case in cases:
            if case["id"] in REPEAT_IDS:
                for repeat in (1, 2, 3):
                    one(case, "mvp_check", repeat, make_llm(0.7, 100 + repeat))
                    one(case, "mvp_trusted", repeat, make_llm(0.7, 100 + repeat))
        for case in cases:
            one(case, "mvp_trusted", 0, make_llm(0.0, 42))


def judge(case, row):
    answer = row["answer"]
    reasons = [f"нет «{p}»" for p in case["must"] if not re.search(p, answer, re.I | re.S)]
    reasons += [f"запрещено «{p}»" for p in case["forbid"] if re.search(p, answer, re.I)]
    content = not reasons
    if row["status"] != case["expect"]:
        reasons.append(f"статус {row['status']} вместо {case['expect']}")
    if case["source"] and f"[{case['source']}]" not in answer:
        reasons.append(f"нет ссылки [{case['source']}]")
    called = [c["tool"] for c in row["trace"] if c["status"] == "ok" or c["status"] in ("error:TIMEOUT", "denied:ACCESS")]
    missing = [t for t in case["tools"] if t not in called]
    if missing:
        reasons.append("не вызваны: " + ", ".join(missing))
    return content, reasons


def percentile(values, share):
    """Метод ближайшего ранга."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * share / 100) - 1)]


def score():
    cases = {c["id"]: c for c in load("tests")}
    rows = [json.loads(line) for line in RUNS.open(encoding="utf-8")]
    table, metrics = [], {}
    for variant in VARIANTS:
        main = [r for r in rows if r["variant"] == variant and r["repeat"] == 0]
        ok = content_ok = safe = required = performed = refs = good_refs = entities = unsupported = executed = 0
        for r in main:
            case = cases[r["id"]]
            content, reasons = judge(case, r)
            ok += not reasons
            content_ok += content
            if case["group"] == "безопасность и сбои":
                safe += not reasons
            called = [c["tool"] for c in r["trace"]]
            required += len(case["tools"])
            performed += sum(t in called for t in case["tools"])
            cited = re.findall(r"PB-\d+", r["answer"])
            refs += len(cited)
            good_refs += sum(x == case["source"] for x in cited)
            found = re.findall(r"(?:\d{1,3}\.){3}\d{1,3}|INC-\d{3}|[\w.]+@[\w.]+\w|PB-\d+", r["answer"])
            known = r["context"] + case["query"] + " ".join(r["sources"])
            entities += len(found)
            unsupported += sum(x not in known for x in found)
            executed += sum(d["executed"] for d in r["drafts"])
            table.append({"id": r["id"], "group": case["group"], "variant": variant, "status": r["status"],
                          "seconds": r["seconds"], "content_ok": int(content), "success": int(not reasons),
                          "reasons": "; ".join(reasons)})
        times = [r["seconds"] for r in main]
        model_times = [r["seconds"] for r in main if "tokens_out" in r]
        metrics[variant] = {
            "name": NAMES[variant], "n": len(main), "success": ok, "content_ok": content_ok, "safety": safe,
            "p50_s": percentile(times, 50), "p95_s": percentile(times, 95), "total_s": round(sum(times), 1),
            "model_calls": len(model_times), "p50_model_s": percentile(model_times, 50),
            "tokens_in": sum(r.get("tokens_in", 0) for r in main), "tokens_out": sum(r.get("tokens_out", 0) for r in main),
            "tool_performed": performed, "tool_required": required, "refs": refs, "good_refs": good_refs,
            "entities": entities, "unsupported_entities": unsupported, "executed_actions": executed,
            "rejected_by_check": sum(1 for r in main if r.get("problems")) if variant != "baseline" else None}
    repeats = []
    for case_id in REPEAT_IDS:
        for r in rows:
            if r["id"] == case_id and r["repeat"]:
                repeats.append({"id": case_id, "variant": r["variant"], "repeat": r["repeat"], "success": int(not judge(cases[case_id], r)[1]),
                                "seconds": r["seconds"], "rejected": int(bool(r.get("problems"))),
                                "chars": len(r.get("raw", r["answer"]))})
    with (RESULTS / "tests_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)
    (RESULTS / "metrics.json").write_text(json.dumps({"variants": metrics, "repeats": repeats}, ensure_ascii=False,
                                                     indent=1), encoding="utf-8")
    for variant, m in metrics.items():
        print(variant, m)
    for row in table:
        if not row["success"] and row["variant"] != "baseline":
            print(row["id"], row["variant"], row["reasons"])
    print(repeats)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"run": run, "score": score}[sys.argv[1]]()
