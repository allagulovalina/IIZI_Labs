"""Поиск и метрики ЛР7: ключевые базовые линии (TF-IDF, BM25), плотный (семантический) поиск, гибрид, разбиение на фрагменты."""
import math
import re
from collections import Counter

import numpy as np

STOP = set("и в во на по с со к ко что как не ли из для при или а о об у же бы от до за ну это то так если ли мне меня можно нужно нельзя "
           "есть быть был была были его ее их он она они мы вы я мой наш ваш там тут где когда кто кому чем чего".split())


def tokens(text):
    return [t for t in re.findall(r"[a-zа-яё0-9]+", text.lower().replace("ё", "е")) if t not in STOP]


def stem5(t):
    """Грубое усечение слова до 5 букв (замена морфологии русского языка); числа и короткие слова не меняются."""
    return t[:5] if len(t) > 5 and not t.isdigit() else t


class TfIdf:
    """Ключевой поиск по точным словам: косинус TF-IDF (без усечения слов)."""
    def __init__(self, docs):
        self.toks = [tokens(d) for d in docs]
        df = Counter(w for t in self.toks for w in set(t))
        n = len(docs)
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        self.vecs = [self._vec(t) for t in self.toks]

    def _vec(self, toks):
        tf = Counter(toks)
        v = {w: c * self.idf.get(w, 0.0) for w, c in tf.items() if w in self.idf}
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / nrm for w, x in v.items()}

    def scores(self, query):
        q = self._vec(tokens(query))
        return np.array([sum(x * d.get(w, 0.0) for w, x in q.items()) for d in self.vecs])


class BM25:
    """Ключевой поиск: BM25 с усечением слов до 5 букв."""
    def __init__(self, docs, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.toks = [[stem5(w) for w in tokens(d)] for d in docs]
        self.tf = [Counter(t) for t in self.toks]
        self.len = np.array([len(t) for t in self.toks], dtype=float)
        self.avg = self.len.mean()
        n = len(docs)
        df = Counter(w for t in self.toks for w in set(t))
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def scores(self, query):
        q = [stem5(w) for w in tokens(query)]
        s = np.zeros(len(self.toks))
        for i, tf in enumerate(self.tf):
            for w in q:
                if w in tf:
                    f = tf[w]
                    s[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return s


def ranking(scores, positive_only=False):
    """Индексы документов по убыванию оценки (стабильно). Для ключевых методов документы с нулевой оценкой не возвращаются."""
    order = np.argsort(-scores, kind="stable")
    if positive_only:
        order = np.array([i for i in order if scores[i] > 0], dtype=int)
    return order


def rrf(rankings, k=60):
    """Гибридный поиск: взаимное слияние рангов (reciprocal rank fusion)."""
    s = Counter()
    for r in rankings:
        for pos, i in enumerate(r, 1):
            s[int(i)] += 1.0 / (k + pos)
    return [i for i, _ in s.most_common()]


def query_metrics(order, relevant_idx, k=3):
    """P@k, R@k, Hit@1 и обратный ранг первого релевантного результата (0, если он не найден) для одного запроса."""
    rel = set(relevant_idx)
    top = [int(i) for i in order[:k]]
    hit = sum(1 for i in top if i in rel)
    rr = 0.0
    for pos, i in enumerate(order, 1):
        if int(i) in rel:
            rr = 1.0 / pos
            break
    return {"p": hit / k, "r": hit / len(rel), "hit1": 1.0 if order is not None and len(order) and int(order[0]) in rel else 0.0, "rr": rr,
            "first_rank": int(round(1 / rr)) if rr else None}


def split_sentences(text):
    parts = re.split(r"(?<=[.!?;])\s+(?=[А-ЯЁA-Z0-9])", text.strip())
    out = []
    for p in parts:
        if out and re.fullmatch(r"\d+\.", out[-1]):         # «1.» — это номер раздела, а не предложение
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def chunk_text(text, size, overlap):
    """Жадная упаковка предложений во фрагменты примерно size символов; перекрытие — последние предложения не короче overlap символов."""
    sents = split_sentences(text)
    chunks, cur = [], []
    for s in sents:
        if cur and sum(len(x) + 1 for x in cur) + len(s) > size:
            chunks.append(" ".join(cur))
            tail, n = [], 0
            for x in reversed(cur):
                if n >= overlap:
                    break
                tail.insert(0, x)
                n += len(x) + 1
            cur = tail if len(tail) < len(cur) else []
        cur.append(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks
