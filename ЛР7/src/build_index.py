"""Построение индекса: эмбеддинги корпуса и схем разбиения длинных документов -> results/index/*.npy + index_meta.json.
Запуск: python src/build_index.py   (llama-server с моделью эмбеддингов поднимается скриптом сам)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import emb  # noqa: E402
import search  # noqa: E402

DATA, OUT = HERE / "data", HERE / "results" / "index"
OUT.mkdir(parents=True, exist_ok=True)
SCHEMES = {"A": (400, 80), "B": (1000, 150), "C": (200, 40)}     # размер и перекрытие в символах; зафиксированы до запуска


def read(p):
    return [json.loads(l) for l in (DATA / p).read_text(encoding="utf-8").splitlines()]


def main():
    corpus, longs = read("corpus.jsonl"), read("long_docs.jsonl")
    meta = {}
    with emb.EmbServer() as srv:
        meta["model"] = srv.info()
        t0 = time.perf_counter()
        tok0 = srv.tokens
        E = srv.embed([d["text"] for d in corpus])
        meta["corpus"] = {"n": len(corpus), "shape": list(E.shape), "build_s": round(time.perf_counter() - t0, 3), "tokens": srv.tokens - tok0,
                          "mean_chars": float(np.mean([len(d["text"]) for d in corpus]))}
        np.save(OUT / "corpus.npy", E)
        for name, (size, ov) in SCHEMES.items():
            chunks = [{"doc": d["id"], "title": d["title"], "i": i, "text": t} for d in longs for i, t in enumerate(search.chunk_text(d["text"], size, ov))]
            t0 = time.perf_counter()
            tok0 = srv.tokens
            C = srv.embed([c["text"] for c in chunks])
            meta[f"chunks_{name}"] = {"size": size, "overlap": ov, "n": len(chunks), "shape": list(C.shape),
                                       "mean_chars": float(np.mean([len(c["text"]) for c in chunks])),
                                       "max_chars": max(len(c["text"]) for c in chunks),
                                       "build_s": round(time.perf_counter() - t0, 3), "tokens": srv.tokens - tok0}
            np.save(OUT / f"chunks_{name}.npy", C)
            (OUT / f"chunks_{name}.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    (OUT / "index_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
