"""Запросы, ответа на которые в корпусе нет: какой score даёт семантический поиск и что он возвращает. Запуск: python src/offtopic.py"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import emb  # noqa: E402

QUERIES = [("вне темы", "рецепт борща с говядиной"), ("вне темы", "расписание электричек до Новосибирска"),
           ("вне темы", "как заварить зелёный чай"), ("вне темы", "кто выиграл чемпионат мира по футболу"),
           ("рядом с темой, в корпусе нет", "как защитить сайт от DDoS-атак"), ("рядом с темой, в корпусе нет", "порядок оформления отпуска"),
           ("рядом с темой, в корпусе нет", "как настроить антивирус на смартфоне")]
corpus = [json.loads(l) for l in (HERE / "data" / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
E = np.load(HERE / "results" / "index" / "corpus.npy")
with emb.EmbServer() as srv:
    Q = srv.embed([emb.INSTRUCTION + q for _, q in QUERIES], batch=1)
out = []
for (kind, q), v in zip(QUERIES, Q):
    s = E @ v
    i = int(np.argmax(s))
    out.append({"kind": kind, "query": q, "top1": corpus[i]["id"], "top1_score": round(float(s[i]), 4), "top1_text": corpus[i]["text"]})
(HERE / "results" / "offtopic.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
for o in out:
    print(o["kind"], "|", o["query"], "|", o["top1"], o["top1_score"])
