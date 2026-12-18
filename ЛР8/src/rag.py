"""Полный RAG: вопрос -> поиск -> контекст -> генерация -> проверка ссылок. Источники формируются приложением из метаданных найденных фрагментов,
а не из текста модели. CLI: python src/rag.py "вопрос" [--k 4] [--role "сотрудник ИТ"]"""
import argparse
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import emb  # noqa: E402
import llm  # noqa: E402
import prompt as P  # noqa: E402
from retrieve import ROLES, Retriever  # noqa: E402


def check_citations(answer, n_context):
    """Ссылки [S#] из ответа: какие реально были в контексте (1..n_context), какие выдуманы."""
    cited = [int(x) for x in re.findall(r"\[S(\d+)\]", answer)]
    return {"cited": sorted(set(cited)), "valid": sorted({c for c in cited if 1 <= c <= n_context}), "invalid": sorted({c for c in cited if not 1 <= c <= n_context})}


def rag_answer(question, retriever, chat, k=4, allowed=None, filter_stage="before", system=P.SYSTEM_V1, wrap=False):
    t0 = time.perf_counter()
    retrieved = retriever.retrieve(question, k=k, allowed=allowed, filter_stage=filter_stage)
    t_ret = time.perf_counter() - t0
    context = P.build_context(retrieved, wrap=wrap)
    g = chat(P.build_messages(question, context, system))
    cit = check_citations(g["text"], len(retrieved))
    sources = [f"[S{i}] {r['source']}, {r['section']} (id={r['chunk_id']})" for i, r in enumerate(retrieved, 1) if i in cit["valid"]]
    return {"question": question, "k": k, "retrieved": retrieved, "context": context, "answer": g["text"], "citations": cit, "sources_shown": sources,
            "t_retrieve_s": round(t_ret, 3), "t_generate_s": round(g["latency_s"], 3), "t_total_s": round(time.perf_counter() - t0, 3),
            "prompt_tokens": g["prompt_tokens"], "completion_tokens": g["completion_tokens"], "finish_reason": g["finish_reason"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--role", default="аналитик ИБ", choices=list(ROLES))
    ap.add_argument("--model", default="qwen2.5-3b-instruct", choices=list(llm.MODELS))
    a = ap.parse_args()
    with emb.EmbServer() as es, llm.LlamaServer(a.model):
        res = rag_answer(a.question, Retriever(es), llm.make_chat(a.model), k=a.k, allowed=ROLES[a.role])
    print("Найдено:", *[f"  [S{i}] {r['chunk_id']} score={r['score']}" for i, r in enumerate(res["retrieved"], 1)], sep="\n")
    print("\nОтвет:\n" + res["answer"])
    print("\nИсточники (по метаданным):", *res["sources_shown"], sep="\n  ")
    if res["citations"]["invalid"]:
        print("ВНИМАНИЕ: модель сослалась на отсутствующие источники:", res["citations"]["invalid"])
