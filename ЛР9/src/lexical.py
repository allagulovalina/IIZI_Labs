"""Лексический поиск BM25 (с усечением слов до 5 букв как грубой заменой морфологии) — как в ЛР7."""
import math
import re
from collections import Counter

import numpy as np

STOP = set("и в во на по с со к ко что как не ли из для при или а о об у же бы от до за это то так если мне меня можно нужно нельзя есть быть был была были его ее их он она они мы вы я там тут где когда кто кому чем чего".split())


def tokens(text):
    return [t for t in re.findall(r"[a-zа-яё0-9]+", text.lower().replace("ё", "е")) if t not in STOP]


def stem5(t):
    return t[:5] if len(t) > 5 and not t.isdigit() else t


class BM25:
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
