"""Генерация ответов для выбранных конфигураций (results/selected_configs.json) по сохранённой выдаче поиска (results/search_runs.jsonl).
Два повтора: rep1 — temperature 0, seed 42 (как в ЛР8); rep2 — temperature 0.3, seed 7 (проверка устойчивости). Результат: results/answers.jsonl.
Запуск: python src/generate.py
"""
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import llm  # noqa: E402
import prompt as P  # noqa: E402

RES = HERE / "results"
MODEL = "qwen2.5-3b-instruct"
REPS = {1: dict(temperature=0.0, seed=42), 2: dict(temperature=0.3, seed=7)}
QS = {q["id"]: q for q in (json.loads(l) for l in (HERE / "data" / "questions.jsonl").read_text(encoding="utf-8").splitlines())}
CHUNKS = {}
for p in (HERE / "results" / "index").glob("chunks_*.json"):
    key = p.stem[len("chunks_"):]
    for c in json.loads(p.read_text(encoding="utf-8")):
        CHUNKS[(key, c["chunk_id"])] = c
CFG = {c["experiment_id"]: c for c in json.loads((HERE / "configs" / "experiments.json").read_text(encoding="utf-8"))}
SEL = json.loads((RES / "selected_configs.json").read_text(encoding="utf-8"))
SEARCH = [json.loads(l) for l in (RES / "search_runs.jsonl").read_text(encoding="utf-8").splitlines()]
OUT = RES / "answers.jsonl"
done = {json.loads(l)["key"] for l in OUT.read_text(encoding="utf-8").splitlines()} if OUT.exists() else set()


def main():
    exps = [SEL["base"], SEL["best"], SEL["compromise"]]
    with llm.LlamaServer(MODEL):
        for rep, kw in REPS.items():
            chat = llm.make_chat(MODEL, **kw)
            for exp in exps:
                c = CFG[exp]
                key_idx = f"{c['chunk_size_chars']}_{c['overlap_chars']}"
                for r in (s for s in SEARCH if s["experiment_id"] == exp):
                    key = f"{exp}|{r['qid']}|rep{rep}"
                    if key in done:
                        continue
                    res = [{"chunk_id": t["chunk_id"], "source": t["doc_id"], "section": f"фрагмент {int(t['chunk_id'].split(':')[1]) + 1}",
                            "text": CHUNKS[(key_idx, t["chunk_id"])]["text"]} for t in r["top"]]
                    context = P.build_context(res)
                    g = chat(P.build_messages(QS[r["qid"]]["question"], context))
                    cited = sorted({int(x) for x in re.findall(r"\[S(\d+)\]", g["text"])})
                    row = {"key": key, "experiment_id": exp, "qid": r["qid"], "rep": rep, "context": context, "top_chunk_ids": [t["chunk_id"] for t in r["top"]],
                           "answer": g["text"], "cited": cited, "invalid_cites": [x for x in cited if not 1 <= x <= len(res)], "t_generate_s": round(g["latency_s"], 3),
                           "prompt_tokens": g["prompt_tokens"], "completion_tokens": g["completion_tokens"], "finish_reason": g["finish_reason"]}
                    with open(OUT, "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done.add(key)
                    print(key, round(g["latency_s"], 1), "с |", g["text"][:70].replace("\n", " "), flush=True)


if __name__ == "__main__":
    main()
    print("done")
