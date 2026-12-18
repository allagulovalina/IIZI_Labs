"""Прогон всех конфигураций поиска из configs/experiments.json на 27 вопросах -> results/search_runs.jsonl и results/summary.csv.
Запуск (после make_data.py и prepare_chunks.py): python src/run_search.py
"""
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import emb  # noqa: E402
import search as S  # noqa: E402

RES = HERE / "results"
QS = [json.loads(l) for l in (HERE / "data" / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
CFGS = json.loads((HERE / "configs" / "experiments.json").read_text(encoding="utf-8"))


def main():
    meta = json.loads((RES / "index" / "index_meta.json").read_text(encoding="utf-8"))
    indexes = {}
    rows = []
    with emb.EmbServer() as es, S.RerankServer() as rr:
        t_embed = []
        qvecs = []
        for q in QS:                                               # эмбеддинг каждого вопроса: один раз, задержка измеряется отдельно
            t0 = time.perf_counter()
            qvecs.append(es.embed([emb.INSTRUCTION + q["question"]], batch=1)[0])
            t_embed.append(time.perf_counter() - t0)
        for cfg in CFGS:
            key = f"{cfg['chunk_size_chars']}_{cfg['overlap_chars']}"
            idx = indexes.setdefault(key, S.ChunkIndex(key))
            for q, qv, te in zip(QS, qvecs, t_embed):
                r = S.retrieve(cfg, idx, qv, q["question"], rr)
                if not cfg["search_mode"].startswith("rerank"):      # время поиска — медиана повторов (поиск занимает доли миллисекунды)
                    r["t_search_ms"] = statistics.median([S.retrieve(cfg, idx, qv, q["question"], rr)["t_search_ms"] for _ in range(15)])
                top = [idx.chunks[i] for i in r["top"]]
                context = "\n".join(c["text"] for c in top)
                row = {"experiment_id": cfg["experiment_id"], "qid": q["id"], "answerable": q["answerable"],
                       "top": [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "score": round(s, 4)} for c, s in zip(top, r["scores"])],
                       "cand_doc_ids": list(dict.fromkeys(idx.chunks[i]["doc_id"] for i in r["cand"])), "context_chars": len(context),
                       "n_chunks_returned": len(top), "t_embed_s": round(te, 4), "t_search_ms": round(r["t_search_ms"], 4), "t_rerank_s": round(r["t_rerank_s"], 4)}
                if q["answerable"]:
                    row.update(S.doc_metrics(top, q["gold_doc_ids"]))
                    row["fact_cov"] = S.fact_coverage(context, q["fact_patterns"])
                    row["cand_hit"] = int(bool(set(q["gold_doc_ids"]) & set(row["cand_doc_ids"])))
                rows.append(row)
    with open(RES / "search_runs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    df = pd.DataFrame(rows)
    df["set"] = df.qid.map({q["id"]: q["set"] for q in QS})
    out = []
    for sname in ("A", "B"):
        for cfg in CFGS:
            x = df[(df.experiment_id == cfg["experiment_id"]) & df.answerable & (df.set == sname)]
            n = df[(df.experiment_id == cfg["experiment_id"]) & (~df.answerable) & (df.set == sname)]
            key = f"{cfg['chunk_size_chars']}_{cfg['overlap_chars']}"
            out.append({"set": sname, "experiment_id": cfg["experiment_id"], "chunk_size": cfg["chunk_size_chars"], "overlap": cfg["overlap_chars"], "mode": cfg["search_mode"],
                        "candidate_n": cfg["candidate_n"], "top_k": cfg["top_k"], "n_questions": len(x), "hit": x.hit.mean(), "recall": x.recall.mean(), "mrr": x.rr.mean(),
                        "fact_cov": x.fact_cov.mean(), "full_fact_share": float((x.fact_cov == 1).mean()), "cand_hit": x.cand_hit.mean(), "ctx_chars": x.context_chars.mean(),
                        "ctx_chars_noans": n.context_chars.mean(), "unique_docs": x.unique_docs.mean(), "n_chunks": meta[key]["n_chunks"],
                        "t_search_ms": x.t_search_ms.mean(), "t_rerank_s": x.t_rerank_s.mean(), "t_embed_s": float(np.median(t_embed))})
    pd.DataFrame(out).to_csv(RES / "summary.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for sname in ("A", "B"):
        print("== набор", sname)
        print(pd.DataFrame([o for o in out if o["set"] == sname]).drop(columns=["set", "experiment_id", "t_embed_s", "ctx_chars_noans", "n_questions"]).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
