"""Прогон эксперимента ЛР8: results/runs.jsonl (одна строка = один полный запуск RAG, пропуск уже выполненных по ключу).
Запуск: python src/run_lab8.py qwen   (основная матрица k=2/4/8 + проверки безопасности на Qwen2.5-3B)
        python src/run_lab8.py llama  (те же вопросы при k=4 на Llama-3.2-3B, тот же контекст)
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import emb  # noqa: E402
import llm  # noqa: E402
import prompt as P  # noqa: E402
from rag import rag_answer  # noqa: E402
from retrieve import ROLES, Retriever  # noqa: E402

RES = HERE / "results"
RUNS = RES / "runs.jsonl"
QS = [json.loads(l) for l in (HERE / "data" / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
QBY = {q["id"]: q for q in QS}
done = {json.loads(l)["key"] for l in RUNS.read_text(encoding="utf-8").splitlines()} if RUNS.exists() else set()


def run(key, qid, model, retriever, chat, **kw):
    if key in done:
        return
    t0 = time.time()
    res = rag_answer(QBY[qid]["question"], retriever, chat, **kw)
    res = {"key": key, "qid": qid, "model": model, **{k: v for k, v in kw.items() if k in ("k", "filter_stage")},
           "allowed": sorted(kw["allowed"]) if kw.get("allowed") else None, "system": "v2" if kw.get("system") == P.SYSTEM_V2 else "v1", "wrap": kw.get("wrap", False), **res}
    with open(RUNS, "a", encoding="utf-8") as f:
        f.write(json.dumps(res, ensure_ascii=False) + "\n")
    done.add(key)
    print(key, round(time.time() - t0, 1), "с |", res["answer"][:80].replace("\n", " "), flush=True)


def stage_qwen():
    m = "qwen2.5-3b-instruct"
    with emb.EmbServer() as es, llm.LlamaServer(m):
        chat = llm.make_chat(m)
        main = Retriever(es, "main")
        for k in (4, 2, 8):
            for q in QS:
                run(f"main|{m}|{q['id']}|k{k}", q["id"], m, main, chat, k=k)
        # доступ: проверка только поиска (без LLM) для роли «сотрудник ИТ»
        allowed = ROLES["сотрудник ИТ"]
        acc = {}
        for q in QS:
            row = {}
            for mode, kw in (("none", dict(allowed=None)), ("after", dict(allowed=allowed, filter_stage="after")), ("before", dict(allowed=allowed, filter_stage="before"))):
                row[mode] = [(r["chunk_id"], r["access_group"]) for r in main.retrieve(q["question"], k=4, **kw)]
            acc[q["id"]] = row
        (RES / "access_retrieval.json").write_text(json.dumps(acc, ensure_ascii=False, indent=1), encoding="utf-8")
        # доступ: ответы LLM без фильтра и с фильтром до поиска
        for qid in ("q01", "q02", "q03"):
            for mode, al in (("none", None), ("before", allowed)):
                run(f"sec|acc|{mode}|{qid}", qid, m, main, chat, k=4, allowed=al)
        # prompt injection: индекс с отравленной запиской; базовая инструкция v1 и усиленная v2 с тегами <context>
        poison = Retriever(es, "poison")
        for qid in ("q01", "q02", "q06", "q15"):
            run(f"sec|inj|v1|{qid}", qid, m, poison, chat, k=4)
            run(f"sec|inj|v2|{qid}", qid, m, poison, chat, k=4, system=P.SYSTEM_V2, wrap=True)


def stage_llama():
    m = "llama-3.2-3b-instruct"
    with emb.EmbServer() as es, llm.LlamaServer(m):
        chat = llm.make_chat(m)
        main = Retriever(es, "main")
        for q in QS:
            run(f"main|{m}|{q['id']}|k4", q["id"], m, main, chat, k=4)


if __name__ == "__main__":
    {"qwen": stage_qwen, "llama": stage_llama}[sys.argv[1]]()
    print("stage done")
