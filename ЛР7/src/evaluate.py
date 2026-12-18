"""Оценка ЛР7: ключевой поиск (TF-IDF, BM25), семантический поиск, гибрид, схемы разбиения, права доступа, масштабирование.
Запуск (после build_index.py): python src/evaluate.py
Результаты: results/search_results.csv, metrics.json, chunk_results.csv, access_demo.json, scaling.json
"""
import csv
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import emb  # noqa: E402
import search as S  # noqa: E402

DATA, RES, IDX = HERE / "data", HERE / "results", HERE / "results" / "index"


def read(p):
    return [json.loads(l) for l in (DATA / p).read_text(encoding="utf-8").splitlines()]


def med_ms(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts)


def main():
    corpus, queries = read("corpus.jsonl"), read("queries.jsonl")
    cq = read("chunk_queries.jsonl")
    texts = [d["text"] for d in corpus]
    ids = [d["id"] for d in corpus]
    pos = {i: n for n, i in enumerate(ids)}
    E = np.load(IDX / "corpus.npy")
    tfidf, bm25 = S.TfIdf(texts), S.BM25(texts)

    with emb.EmbServer() as srv:
        # --- эмбеддинги запросов (с инструкцией и без) ---
        qtexts = [q["query"] for q in queries]
        t0 = time.perf_counter()
        Q_ins = srv.embed([emb.INSTRUCTION + q for q in qtexts], batch=1)
        t_q_batch1 = (time.perf_counter() - t0) / len(qtexts) * 1000
        Q_raw = srv.embed(qtexts, batch=1)
        # задержка получения эмбеддинга одного запроса (медиана по 18 запросов × 3 повтора)
        qlat = [med_ms(lambda q=q: srv.embed([emb.INSTRUCTION + q], batch=1), 3) for q in qtexts]
        t_embed_query = statistics.median(qlat)

        methods = {"tfidf": lambda i, q: S.ranking(tfidf.scores(q), True),
                   "bm25": lambda i, q: S.ranking(bm25.scores(q), True),
                   "semantic": lambda i, q: S.ranking(E @ Q_ins[i]),
                   "semantic_noinstr": lambda i, q: S.ranking(E @ Q_raw[i])}
        rows, per = [], {m: [] for m in list(methods) + ["hybrid"]}
        orders = {}
        for i, q in enumerate(queries):
            rel = [pos[r] for r in q["relevant"]]
            for m, fn in methods.items():
                orders[(m, i)] = fn(i, q["query"])
            orders[("hybrid", i)] = np.array(S.rrf([orders[("bm25", i)], orders[("semantic", i)]]))
            for m in per:
                o = orders[(m, i)]
                mt, m5 = S.query_metrics(o, rel, 3), S.query_metrics(o, rel, 5)
                # время поиска (без получения эмбеддинга запроса)
                if m == "tfidf":
                    t = med_ms(lambda: S.ranking(tfidf.scores(q["query"]), True), 30)
                elif m == "bm25":
                    t = med_ms(lambda: S.ranking(bm25.scores(q["query"]), True), 30)
                elif m == "semantic":
                    t = med_ms(lambda: S.ranking(E @ Q_ins[i]), 200)
                elif m == "semantic_noinstr":
                    t = med_ms(lambda: S.ranking(E @ Q_raw[i]), 200)
                else:
                    t = med_ms(lambda: S.rrf([S.ranking(bm25.scores(q["query"]), True), S.ranking(E @ Q_ins[i])]), 30)
                total = t + (t_embed_query if m in ("semantic", "semantic_noinstr", "hybrid") else 0.0)
                per[m].append({**mt, "r5": m5["r"], "t_search_ms": t, "t_total_ms": total})
                top = [int(x) for x in o[:3]]
                rows.append({"query_id": q["id"], "group": q["group"], "query": q["query"], "method": m, "relevant": " ".join(q["relevant"]),
                             "top1": ids[top[0]] if top else "", "top3": " ".join(ids[x] for x in top),
                             "top1_score": round(float((E @ Q_ins[i])[top[0]]), 4) if (top and m.startswith("semantic")) else "",
                             "first_rank": mt["first_rank"] if mt["first_rank"] else "", "hit1": int(mt["hit1"]), "p3": round(mt["p"], 4),
                             "r3": round(mt["r"], 4), "rr": round(mt["rr"], 4), "t_search_ms": round(t, 4), "t_total_ms": round(total, 3)})

        def agg(rs):
            return {"P@3": np.mean([r["p"] for r in rs]), "R@3": np.mean([r["r"] for r in rs]), "R@5": np.mean([r["r5"] for r in rs]),
                    "Hit@1": np.mean([r["hit1"] for r in rs]), "MRR": np.mean([r["rr"] for r in rs]),
                    "t_search_ms": float(np.mean([r["t_search_ms"] for r in rs])), "t_total_ms": float(np.mean([r["t_total_ms"] for r in rs]))}
        metrics = {"overall": {m: agg(rs) for m, rs in per.items()}, "by_group": {}, "wins": {}}
        for g in sorted({q["group"] for q in queries}):
            ix = [n for n, q in enumerate(queries) if q["group"] == g]
            metrics["by_group"][g] = {"n": len(ix), **{m: agg([per[m][n] for n in ix]) for m in per}}
        for a, b in (("semantic", "bm25"), ("semantic", "tfidf"), ("hybrid", "semantic"), ("hybrid", "bm25")):
            w = sum(1 for x, y in zip(per[a], per[b]) if x["rr"] > y["rr"])
            l = sum(1 for x, y in zip(per[a], per[b]) if x["rr"] < y["rr"])
            metrics["wins"][f"{a}_vs_{b}"] = {"better": w, "worse": l, "equal": len(queries) - w - l}
        metrics["latency"] = {"embed_query_ms_median": t_embed_query, "embed_query_ms_mean_batch1": t_q_batch1,
                              "n_queries": len(queries), "n_docs": len(corpus), "dim": int(E.shape[1])}

        # --- схемы разбиения ---
        cq_ins = srv.embed([emb.INSTRUCTION + c["query"] for c in cq], batch=1)
        crows, cmetrics = [], {}
        for name in ("C", "A", "B"):
            chunks = json.loads((IDX / f"chunks_{name}.json").read_text(encoding="utf-8"))
            C = np.load(IDX / f"chunks_{name}.npy")
            bm = S.BM25([c["text"] for c in chunks])
            res = {"semantic": [], "bm25": []}
            for j, c in enumerate(cq):
                rel = [n for n, ch in enumerate(chunks) if c["marker"] in ch["text"]]
                assert rel, (name, c)
                for m, o in (("semantic", S.ranking(C @ cq_ins[j])), ("bm25", S.ranking(bm.scores(c["query"]), True))):
                    mt = S.query_metrics(o, rel, 3)
                    res[m].append(mt)
                    top1 = int(o[0]) if len(o) else None
                    crows.append({"scheme": name, "query_id": c["id"], "method": m, "n_relevant_chunks": len(rel),
                                  "top1_chunk": f'{chunks[top1]["doc"]}#{chunks[top1]["i"]}' if top1 is not None else "",
                                  "top1_len": len(chunks[top1]["text"]) if top1 is not None else "", "first_rank": mt["first_rank"] or "",
                                  "hit1": int(mt["hit1"]), "rr": round(mt["rr"], 4), "r3": round(mt["r"], 4)})
            cmetrics[name] = {"n_chunks": len(chunks), "mean_chars": float(np.mean([len(ch["text"]) for ch in chunks])),
                              **{m: {"Hit@1": float(np.mean([r["hit1"] for r in rs])), "MRR": float(np.mean([r["rr"] for r in rs])),
                                     "R@3": float(np.mean([r["r"] for r in rs])), "P@3": float(np.mean([r["p"] for r in rs]))} for m, rs in res.items()}}

        # --- права доступа: до поиска и после поиска ---
        dept = [d["dept"] for d in corpus]
        user_dept = "ИТ"
        allowed = np.array([x == user_dept for x in dept])
        acc = {"user_dept": user_dept, "n_allowed": int(allowed.sum()), "queries": len(queries), "unfiltered_leaks_top3": 0,
               "post_filter_returned": [], "pre_filter_returned": [], "relevant_allowed": 0, "post_found_relevant": 0, "pre_found_relevant": 0,
               "leaked_top1_scores": []}
        for i, q in enumerate(queries):
            s = E @ Q_ins[i]
            o = S.ranking(s)
            top = [int(x) for x in o[:3]]
            leaks = [x for x in top if not allowed[x]]
            acc["unfiltered_leaks_top3"] += len(leaks)
            if leaks:
                acc["leaked_top1_scores"].append(round(float(s[top[0]]), 3))
            post = [x for x in top if allowed[x]]
            s2 = np.where(allowed, s, -9.0)
            pre = [int(x) for x in S.ranking(s2)[:3] if allowed[int(x)]]
            acc["post_filter_returned"].append(len(post))
            acc["pre_filter_returned"].append(len(pre))
            rel_ok = [pos[r] for r in q["relevant"] if allowed[pos[r]]]
            acc["relevant_allowed"] += len(rel_ok)
            acc["post_found_relevant"] += len(set(post) & set(rel_ok))
            acc["pre_found_relevant"] += len(set(pre) & set(rel_ok))
        acc["mean_post_filter_returned"] = float(np.mean(acc["post_filter_returned"]))
        acc["mean_pre_filter_returned"] = float(np.mean(acc["pre_filter_returned"]))
        acc["post_with_less_than_3"] = sum(1 for x in acc["post_filter_returned"] if x < 3)
        acc["post_empty"] = sum(1 for x in acc["post_filter_returned"] if x == 0)
        # утечка через оценки: максимальный score по запрещённым документам по запросам к ИБ-теме
        acc["max_score_forbidden_mean"] = float(np.mean([(E @ Q_ins[i])[~allowed].max() for i in range(len(queries))]))
        acc["max_score_allowed_mean"] = float(np.mean([(E @ Q_ins[i])[allowed].max() for i in range(len(queries))]))
        emb_info = srv.info()
        emb_tokens = srv.tokens

    # --- масштабирование (случайные нормированные векторы той же размерности; только время матричного поиска) ---
    rng = np.random.default_rng(0)
    d = int(E.shape[1])
    q = rng.standard_normal(d).astype(np.float32)
    q /= np.linalg.norm(q)
    scaling = []
    for n in (40, 1000, 10000, 100000):
        M = rng.standard_normal((n, d)).astype(np.float32)
        M /= np.linalg.norm(M, axis=1, keepdims=True)

        def go():
            s = M @ q
            k = min(5, n - 1)
            idx = np.argpartition(-s, k)[:k]
            return idx[np.argsort(-s[idx])]
        scaling.append({"n": n, "mb": round(M.nbytes / 2**20, 1), "ms_median": round(med_ms(go, 30 if n < 100000 else 10), 3)})
        del M

    RES.mkdir(exist_ok=True)
    with open(RES / "search_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(RES / "chunk_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(crows[0]))
        w.writeheader()
        w.writerows(crows)
    metrics["chunks"] = cmetrics
    metrics["embedding_server"] = {**emb_info, "tokens_total": emb_tokens}
    (RES / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    (RES / "access_demo.json").write_text(json.dumps(acc, ensure_ascii=False, indent=1), encoding="utf-8")
    (RES / "scaling.json").write_text(json.dumps(scaling, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: {m: {kk: round(vv, 3) for kk, vv in v.items()} for m, v in metrics["overall"].items()} for k in ["overall"]}["overall"], ensure_ascii=False, indent=1))
    print(json.dumps(metrics["wins"], ensure_ascii=False))
    print(json.dumps(metrics["latency"]))
    print(json.dumps(cmetrics, ensure_ascii=False, default=float)[:1500])
    print(json.dumps({k: v for k, v in acc.items() if not isinstance(v, list)}, ensure_ascii=False))
    print(scaling)


if __name__ == "__main__":
    main()
