"""Разбиение документов на фрагменты (размер и перекрытие в СИМВОЛАХ, по листингу методических указаний) и эмбеддинги -> results/index/.
Запуск: python src/prepare_chunks.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import emb  # noqa: E402

OUT = HERE / "results" / "index"
CHUNKINGS = [(300, 100), (600, 100), (1200, 100), (600, 0), (600, 200)]   # зафиксированы по методическим указаниям до запуска


def chunks_for(doc, size=600, overlap=100):
    if not 0 <= overlap < size:
        raise ValueError("Требуется 0 <= overlap < size")
    text = " ".join(doc["text"].split())
    pos, result = 0, []
    while pos < len(text):
        end = min(pos + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", pos + size // 2, end)          # граница по пробелу, не раньше середины окна
            if cut > pos:
                end = cut
        fragment = text[pos:end].strip()
        if fragment:
            result.append({"doc_id": doc["doc_id"], "chunk_id": f'{doc["doc_id"]}:{len(result)}', "title": doc["title"], "text": fragment})
        if end >= len(text):
            break
        pos = max(pos + 1, end - overlap)
    return result


def main():
    docs = [json.loads(l) for l in (HERE / "data" / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
    total_chars = sum(len(" ".join(d["text"].split())) for d in docs)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    with emb.EmbServer() as srv:
        meta["model"] = srv.info()
        for size, ov in CHUNKINGS:
            chunks = [c for d in docs for c in chunks_for(d, size, ov)]
            t0, tok0 = time.perf_counter(), srv.tokens
            E = srv.embed([c["text"] for c in chunks])
            dt = time.perf_counter() - t0
            key = f"{size}_{ov}"
            np.save(OUT / f"emb_{key}.npy", E)
            (OUT / f"chunks_{key}.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
            meta[key] = {"size": size, "overlap": ov, "n_chunks": len(chunks), "mean_chars": float(np.mean([len(c["text"]) for c in chunks])),
                         "max_chars": max(len(c["text"]) for c in chunks), "chars_indexed": sum(len(c["text"]) for c in chunks), "chars_corpus": total_chars,
                         "build_s": round(dt, 2), "tokens": srv.tokens - tok0, "matrix_kb": round(E.nbytes / 1024, 1),
                         "docs_with_multiple_chunks": len({c["doc_id"] for c in chunks if not c["chunk_id"].endswith(":0")})}
    (OUT / "index_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in meta.items():
        if k != "model":
            print(k, {x: v[x] for x in ("n_chunks", "mean_chars", "max_chars", "chars_indexed", "build_s", "tokens", "docs_with_multiple_chunks")})


if __name__ == "__main__":
    main()
