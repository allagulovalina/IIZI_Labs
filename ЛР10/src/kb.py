"""Поиск по базе знаний из ЛР9: гибрид (эмбеддинги Qwen3-Embedding + TF-IDF по символьным 3–5-граммам, RRF c = 60), фрагменты 600/100, top-2.
Заменяет поиск по пересечению слов из примера методических указаний; интерфейс инструмента не меняется."""
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import emb

KB = Path(__file__).resolve().parents[1] / "data" / "kb"
TOP_K, RRF_C = 2, 60


class KnowledgeBase:
    def __init__(self, server, extra_chunks=()):
        self.server = server
        self.chunks = json.loads((KB / "chunks_600_100.json").read_text(encoding="utf-8"))
        self.E = np.load(KB / "emb_600_100.npy")
        if extra_chunks:                # используется только в проверке prompt injection
            self.chunks = self.chunks + list(extra_chunks)
            self.E = np.vstack([self.E, server.embed([c["text"] for c in extra_chunks])])
        self.tfidf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5))
        self.lex = self.tfidf.fit_transform([c["text"] for c in self.chunks])

    def search(self, query):
        qv = self.server.embed([emb.INSTRUCTION + query])[0]
        total = np.zeros(len(self.chunks))
        for scores in (self.E @ qv, (self.lex @ self.tfidf.transform([query]).T).toarray().ravel()):
            order = np.argsort(-scores, kind="stable")
            total[order] += 1.0 / (RRF_C + np.arange(1, len(order) + 1))
        return [{"id": self.chunks[i]["chunk_id"], "doc_id": self.chunks[i]["doc_id"], "text": self.chunks[i]["text"]}
                for i in np.argsort(-total, kind="stable")[:TOP_K]]
