"""Поиск ЛР9: плотный (эмбеддинги), лексический (TF-IDF по символьным 3–5-граммам, BM25), гибрид RRF (c = 60), двухэтапный поиск с нейронным
переранжированием (bge-reranker-v2-m3 через llama-server --reranking), метрики на уровне doc_id."""
import json
import re
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import lexical

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
RERANK_PORT = 1236
RERANK_MODEL = ROOT / "_tools" / "models" / "bge-reranker-v2-m3-Q8_0.gguf"
RRF_C = 60


class RerankServer:
    """llama-server с моделью переранжирования; оценка пары «вопрос — фрагмент» — логит cross-encoder."""
    def __enter__(self):
        self.proc = subprocess.Popen([str(ROOT / "_tools" / "llamacpp" / "llama-server.exe"), "-m", str(RERANK_MODEL), "--reranking", "--host", "127.0.0.1",
                                      "--port", str(RERANK_PORT), "-c", "4096", "-b", "2048", "-ub", "2048", "-t", "4", "--alias", "bge-reranker-v2-m3"],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0 = time.time()
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{RERANK_PORT}/health", timeout=2)
                break
            except Exception:
                if time.time() - t0 > 120:
                    self.proc.kill()
                    raise RuntimeError("llama-server (reranker) не запустился")
                time.sleep(0.3)
        return self

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def scores(self, query, texts):
        req = urllib.request.Request(f"http://127.0.0.1:{RERANK_PORT}/v1/rerank", headers={"Content-Type": "application/json"},
                                     data=json.dumps({"model": "bge-reranker-v2-m3", "query": query, "documents": texts}).encode("utf-8"))
        d = json.loads(urllib.request.urlopen(req, timeout=300).read().decode("utf-8"))
        s = np.zeros(len(texts))
        for r in d["results"]:
            s[r["index"]] = r["relevance_score"]
        return s


class ChunkIndex:
    def __init__(self, key):
        d = HERE / "results" / "index"
        self.chunks = json.loads((d / f"chunks_{key}.json").read_text(encoding="utf-8"))
        self.E = np.load(d / f"emb_{key}.npy")
        texts = [c["text"] for c in self.chunks]
        self.tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
        self.lex = self.tfidf.fit_transform(texts)
        self.bm25 = lexical.BM25(texts)

    def dense(self, qv):
        return self.E @ qv

    def tfidf_scores(self, question):
        return (self.lex @ self.tfidf.transform([question]).T).toarray().ravel()

    def bm25_scores(self, question):
        return self.bm25.scores(question)


def order_of(scores):
    return np.argsort(-scores, kind="stable")


def rrf_order(score_arrays, c=RRF_C):
    """Reciprocal Rank Fusion по полным ранжированиям: sum 1 / (c + rank)."""
    total = np.zeros(len(score_arrays[0]))
    for s in score_arrays:
        ranks = np.empty(len(s), dtype=int)
        ranks[order_of(s)] = np.arange(1, len(s) + 1)
        total += 1.0 / (c + ranks)
    return order_of(total), total


def first_stage(mode, idx, qv, question):
    """Полный порядок первого этапа и оценки (для rerank_* — порядок исходного этапа)."""
    if mode in ("dense", "rerank_dense"):
        s = idx.dense(qv)
        return order_of(s), s
    if mode == "tfidf":
        s = idx.tfidf_scores(question)
        return order_of(s), s
    if mode == "bm25":
        s = idx.bm25_scores(question)
        return order_of(s), s
    if mode in ("hybrid_tfidf", "rerank_hybrid"):
        return rrf_order([idx.dense(qv), idx.tfidf_scores(question)])
    if mode == "hybrid_bm25":
        return rrf_order([idx.dense(qv), idx.bm25_scores(question)])
    raise ValueError(mode)


def retrieve(cfg, idx, qv, question, rr=None):
    """Вернуть {top: [индексы фрагментов], scores, cand: [индексы кандидатов], t_search_ms, t_rerank_s}."""
    t0 = time.perf_counter()
    order, sc = first_stage(cfg["search_mode"], idx, qv, question)
    t_search = (time.perf_counter() - t0) * 1000
    cand = [int(i) for i in order[:cfg["candidate_n"]]]
    t_rerank = 0.0
    if cfg["search_mode"].startswith("rerank"):
        t1 = time.perf_counter()
        rs = rr.scores(question, [idx.chunks[i]["text"] for i in cand])
        t_rerank = time.perf_counter() - t1
        o = np.argsort(-rs, kind="stable")[:cfg["top_k"]]
        top, scores = [cand[int(j)] for j in o], [float(rs[int(j)]) for j in o]
    else:
        top = cand[:cfg["top_k"]]
        scores = [float(sc[i]) for i in top]
    return {"top": top, "scores": scores, "cand": cand, "t_search_ms": t_search, "t_rerank_s": t_rerank}


def doc_metrics(top_chunks, gold_ids):
    """Метрики на уровне doc_id по листингу методических указаний: при нескольких фрагментах одного документа учитывается первое появление."""
    ids = list(dict.fromkeys(c["doc_id"] for c in top_chunks))
    gold = set(gold_ids)
    found = gold.intersection(ids)
    first = next((i for i, d in enumerate(ids, 1) if d in gold), None)
    return {"hit": int(bool(found)), "recall": len(found) / len(gold), "rr": 1 / first if first else 0.0, "unique_docs": len(ids)}


def fact_coverage(context, patterns):
    """Доля проверочных фактов вопроса, присутствующих в переданном модели тексте (строже, чем попадание в документ)."""
    return sum(bool(re.search(p, context, re.I)) for p in patterns) / len(patterns)
