"""Загрузка документов: data/documents/*.md -> data/corpus.jsonl (фрагменты с метаданными) и results/index/emb.npy (эмбеддинги).
Формат документа: '# Название', 'source: файл', далее разделы '## <раздел> {access=<группа>}' и текст раздела; один раздел = один фрагмент.
Запуск: python src/ingest.py [poison]   ('poison' — индекс с документом, содержащим внедрённую инструкцию, для проверки prompt injection)
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import emb  # noqa: E402


def parse(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    title = lines[0][2:].strip()
    source = lines[1].split(":", 1)[1].strip()
    chunks, cur = [], None
    for ln in lines[2:]:
        m = re.match(r"## (.+?) \{access=(.+?)\}$", ln)
        if m:
            cur = {"section": m.group(1), "access_group": m.group(2), "text": ""}
            chunks.append(cur)
        elif cur is not None and ln.strip():
            cur["text"] = (cur["text"] + " " + ln.strip()).strip()
    slug = path.stem
    out = []
    for i, c in enumerate(chunks, 1):
        n = int(re.match(r"(?:п\.\s*)?(\d+)", c["section"]).group(1))
        out.append({"chunk_id": f"{slug}_{n:02d}", "doc": title, "source": source, "section": c["section"],
                    "access_group": c["access_group"], "text": c["text"]})
    return out


def main(poison=False):
    files = sorted((HERE / "data" / "documents").glob("*.md"))
    if poison:
        files += [HERE / "data" / "poison" / "poisoned_note.md"]
    chunks = [c for f in files for c in parse(f)]
    ids = [c["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids)), "повторяющиеся chunk_id"
    name = "poison" if poison else "main"
    out = HERE / "results" / "index"
    out.mkdir(parents=True, exist_ok=True)
    with emb.EmbServer() as srv:
        t0 = time.perf_counter()
        E = srv.embed([c["text"] for c in chunks])
        dt = time.perf_counter() - t0
        info = srv.info()
    np.save(out / f"emb_{name}.npy", E)
    with open((HERE / "data" / "corpus.jsonl") if not poison else (out / "corpus_poison.jsonl"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    meta = {"index": name, "documents": len(files), "chunks": len(chunks), "shape": list(E.shape), "build_s": round(dt, 2),
            "mean_chars": float(np.mean([len(c["text"]) for c in chunks])), "max_chars": max(len(c["text"]) for c in chunks), "model": info}
    (out / f"index_meta_{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in meta.items() if k != "model"}, ensure_ascii=False))


if __name__ == "__main__":
    main(len(sys.argv) > 1 and sys.argv[1] == "poison")
