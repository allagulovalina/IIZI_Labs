"""Графики ЛР7 из сохранённых результатов -> results/chart_*.png. Запуск: python src/analyze_lab7.py"""
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
BLUE, ORANGE, GREEN, GRAY = "#2a6f97", "#e07a1f", "#3a9d5d", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
M = json.loads((RES / "metrics.json").read_text(encoding="utf-8"))
NAMES = {"tfidf": "TF-IDF", "bm25": "BM25", "semantic": "Семантический", "hybrid": "Гибрид (RRF)"}

# 1. метрики по методам
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ms = list(NAMES)
x = np.arange(len(ms))
w = 0.26
for k, (metric, col) in enumerate((("MRR", BLUE), ("R@3", ORANGE), ("Hit@1", GREEN))):
    vals = [M["overall"][m][metric] for m in ms]
    b = ax.bar(x + (k - 1) * w, vals, w, label=metric, color=col)
    ax.bar_label(b, fmt="%.2f", fontsize=8)
ax.set_xticks(x, [NAMES[m] for m in ms])
ax.set_ylim(0, 1.12)
ax.set_ylabel("значение метрики")
ax.legend(ncol=3, frameon=False, loc="upper left")
ax.set_title("Качество поиска на 18 запросах")
fig.tight_layout()
fig.savefig(RES / "chart_methods.png", dpi=200)
plt.close(fig)

# 2. MRR по группам запросов
groups = list(M["by_group"])
fig, ax = plt.subplots(figsize=(7.2, 3.4))
x = np.arange(len(groups))
w = 0.26
for k, (m, col) in enumerate((("bm25", GRAY), ("semantic", BLUE), ("hybrid", ORANGE))):
    vals = [M["by_group"][g][m]["MRR"] for g in groups]
    b = ax.bar(x + (k - 1) * w, vals, w, label=NAMES[m], color=col)
    ax.bar_label(b, fmt="%.2f", fontsize=8)
ax.set_xticks(x, [f'{g}\n(n={M["by_group"][g]["n"]})' for g in groups])
ax.set_ylim(0, 1.15)
ax.set_ylabel("MRR")
ax.legend(ncol=3, frameon=False, loc="lower left")
ax.set_title("MRR по группам запросов")
fig.tight_layout()
fig.savefig(RES / "chart_groups.png", dpi=200)
plt.close(fig)

# 3. схемы разбиения
order = sorted(M["chunks"], key=lambda s: M["chunks"][s]["mean_chars"])
fig, ax = plt.subplots(figsize=(7.2, 3.4))
x = np.arange(len(order))
w = 0.34
for k, (m, col) in enumerate((("bm25", GRAY), ("semantic", BLUE))):
    vals = [M["chunks"][s][m]["MRR"] for s in order]
    b = ax.bar(x + (k - 0.5) * w, vals, w, label=NAMES[m], color=col)
    ax.bar_label(b, fmt="%.2f", fontsize=8)
ax.set_xticks(x, [f'схема {s}\n≈{M["chunks"][s]["mean_chars"]:.0f} симв., {M["chunks"][s]["n_chunks"]} фр.' for s in order])
ax.set_ylim(0, 1.15)
ax.set_ylabel("MRR (12 запросов)")
ax.legend(ncol=2, frameon=False, loc="lower right")
ax.set_title("Влияние размера фрагмента")
fig.tight_layout()
fig.savefig(RES / "chart_chunks.png", dpi=200)
plt.close(fig)

# 4. масштабирование
sc = json.loads((RES / "scaling.json").read_text(encoding="utf-8"))
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.loglog([s["n"] for s in sc], [s["ms_median"] for s in sc], "o-", color=BLUE)
for s in sc:
    ax.annotate(f'{s["ms_median"]:.3g} мс', (s["n"], s["ms_median"]), textcoords="offset points", xytext=(6, -12), fontsize=8)
ax.axhline(M["latency"]["embed_query_ms_median"], color=ORANGE, ls="--")
ax.text(45, M["latency"]["embed_query_ms_median"] * 1.15, f'получение эмбеддинга запроса ≈ {M["latency"]["embed_query_ms_median"]:.0f} мс', color=ORANGE, fontsize=8)
ax.set_xlabel("число векторов (размерность 1024)")
ax.set_ylabel("время точного поиска top-5, мс")
ax.set_title("Полный перебор на NumPy (случайные векторы)")
fig.tight_layout()
fig.savefig(RES / "chart_scaling.png", dpi=200)
plt.close(fig)

# 5. проекция эмбеддингов корпуса (PCA через SVD)
corpus = [json.loads(l) for l in (HERE / "data" / "corpus.jsonl").read_text(encoding="utf-8").splitlines()]
E = np.load(RES / "index" / "corpus.npy")
X = E - E.mean(0)
U, S, Vt = np.linalg.svd(X, full_matrices=False)
P = X @ Vt[:2].T
cats = [c for c, _ in Counter(d["category"] for d in corpus).most_common(6)]
cols = [BLUE, ORANGE, GREEN, "#9b59b6", "#c0392b", "#16a085"]
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for i, d in enumerate(corpus):
    if d["category"] in cats:
        ax.scatter(*P[i], color=cols[cats.index(d["category"])], s=34)
    else:
        ax.scatter(*P[i], color="#c9c9c9", s=24)
for c, col in zip(cats, cols):
    ax.scatter([], [], color=col, label=c)
ax.scatter([], [], color="#c9c9c9", label="остальные")
ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
ax.set_xlabel(f"1-я главная компонента ({S[0] ** 2 / (S ** 2).sum() * 100:.0f} % дисперсии)")
ax.set_ylabel(f"2-я главная компонента ({S[1] ** 2 / (S ** 2).sum() * 100:.0f} %)")
ax.set_title("Эмбеддинги 40 документов, проекция на плоскость")
fig.tight_layout()
fig.savefig(RES / "chart_pca.png", dpi=200)
plt.close(fig)
print("charts ok")
