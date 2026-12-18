"""Поиск top-k по индексу ЛР7-типа (нормированные эмбеддинги, косинус = скалярное произведение) с фильтрацией по группе доступа."""
import json
import time
from pathlib import Path

import numpy as np

import emb

HERE = Path(__file__).resolve().parents[1]
ROLES = {"аналитик ИБ": None, "сотрудник ИТ": {"ИТ"}, "сотрудник HR": {"HR"}}      # None — все группы


class Retriever:
    def __init__(self, srv, index="main"):
        self.srv = srv
        path = HERE / "data" / "corpus.jsonl" if index == "main" else HERE / "results" / "index" / "corpus_poison.jsonl"
        self.chunks = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
        self.E = np.load(HERE / "results" / "index" / f"emb_{index}.npy")

    def scores(self, query):
        q = self.srv.embed([emb.INSTRUCTION + query], batch=1)[0]
        return self.E @ q

    def retrieve(self, query, k=4, allowed=None, filter_stage="before"):
        """Вернуть top-k: [{chunk_id, text, source, section, access_group, score}].
        allowed — множество допустимых групп доступа (None — без ограничений);
        filter_stage: 'before' — права применяются до ранжирования (выдача всегда полная), 'after' — к уже найденным top-k."""
        s = self.scores(query)
        allow = np.ones(len(s), dtype=bool) if allowed is None else np.array([c["access_group"] in allowed for c in self.chunks])
        if filter_stage == "before":
            order = [int(i) for i in np.argsort(-np.where(allow, s, -9.0), kind="stable")[:k] if allow[int(i)]]
        else:
            order = [int(i) for i in np.argsort(-s, kind="stable")[:k] if allow[int(i)]]
        return [{**{x: self.chunks[i][x] for x in ("chunk_id", "text", "source", "section", "access_group")}, "score": round(float(s[i]), 4)} for i in order]
