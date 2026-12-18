"""ЛР4: мини-бенчмарк двух локальных моделей на классификации ИБ-событий.

Этапы (запускаются по очереди, каждый пропускает уже сделанное):
    python src/run_lab4.py main      # 30 примеров x 2 модели
    python src/run_lab4.py repeat    # 5 самых сложных примеров, по 3 дополнительных запуска
    python src/run_lab4.py judge     # перекрёстный LLM-as-a-Judge на 10 примерах
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "ЛР1" / "src"))
from openai import OpenAI  # noqa: E402
from server import LlamaServer  # noqa: E402

from config import *  # noqa: E402,F401,F403

RES = HERE / "results"
OUT = RES / "raw_results.jsonl"
tests = pd.read_csv(HERE / "tests.csv", encoding="utf-8")


def done_keys():
    return {json.loads(l)["key"] for l in OUT.read_text(encoding="utf-8").splitlines()} if OUT.exists() else set()


def call(client, model, key, stage, test_id, system, user, extra=None, done=()):
    if key in done:
        return
    rec = {"key": key, "stage": stage, "model": model, "test_id": int(test_id), "prompt_version": PROMPT_VERSION,
           "params": PARAMS, "latency_s": None, "raw": None, "finish_reason": None, "completion_tokens": None,
           "prompt_tokens": None, "error": None}
    rec.update(extra or {})
    t0 = time.perf_counter()
    try:
        r = client.chat.completions.create(model=model, messages=[{"role": "system", "content": system},
                                                                  {"role": "user", "content": user}], **PARAMS)
        rec["latency_s"] = round(time.perf_counter() - t0, 3)
        rec.update(raw=r.choices[0].message.content, finish_reason=r.choices[0].finish_reason,
                   completion_tokens=r.usage.completion_tokens, prompt_tokens=r.usage.prompt_tokens)
    except Exception as exc:
        rec["latency_s"] = round(time.perf_counter() - t0, 3)
        rec["error"] = f"{type(exc).__name__}: {exc}"
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(key, rec["latency_s"], rec["completion_tokens"], rec["error"], flush=True)


def parse_label(raw):
    import re
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
    try:
        d = json.loads(s)
        return d["label"] if d.get("label") in ("normal", "suspicious") else "parse_error"
    except Exception:
        return "parse_error"


def with_server(model, fn):
    with LlamaServer(model, port=1234, ctx=4096, threads=4) as srv:
        fn(OpenAI(base_url=srv.base_url, api_key="not-needed", timeout=900, max_retries=0))


def stage_main():
    done = done_keys()
    for m in MODELS:
        def fn(c):
            for _, t in tests.iterrows():
                call(c, m, f"main_{m}_{t.id}", "main", t.id, SYSTEM, t.input, done=done)
        with_server(m, fn)


def hard_ids():
    p = RES / "hard_ids.json"
    if p.exists():
        return json.loads(p.read_text())
    raw = pd.read_json(OUT, lines=True)
    raw = raw[raw.stage == "main"].copy()
    raw["pred"] = raw.raw.map(parse_label)
    raw = raw.merge(tests[["id", "expected_label", "difficulty"]], left_on="test_id", right_on="id")
    raw["err"] = raw.pred != raw.expected_label
    score = raw.groupby("test_id").err.sum()
    order = sorted(score.index, key=lambda i: (-score[i], i))
    ids = [int(i) for i in order[:N_HARD]]
    p.write_text(json.dumps(ids))
    return ids


def stage_repeat():
    ids = hard_ids()
    done = done_keys()
    for m in MODELS:
        def fn(c):
            for i in ids:
                for k in range(1, REPEATS + 1):
                    call(c, m, f"rep_{m}_{i}_{k}", "repeat", i, SYSTEM, tests[tests.id == i].input.iloc[0],
                         extra={"repeat": k}, done=done)
        with_server(m, fn)


def stage_judge():
    raw = pd.read_json(OUT, lines=True)
    main = raw[raw.stage == "main"].set_index(["model", "test_id"])
    done = done_keys()
    for judge in MODELS:
        other = [m for m in MODELS if m != judge][0]

        def fn(c):
            for i in SAMPLE_IDS:
                ev = tests[tests.id == i].input.iloc[0]
                ans = main.loc[(other, i), "raw"]
                user = f"Исходный запрос (событие): {ev}\n\nОтвет оцениваемой модели: {ans}"
                call(c, judge, f"judge_{judge}_on_{other}_{i}", "judge", i, JUDGE_SYSTEM, user,
                     extra={"judged_model": other}, done=done)
        with_server(judge, fn)


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    {"main": stage_main, "repeat": stage_repeat, "judge": stage_judge}[sys.argv[1]]()
