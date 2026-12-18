"""Графики ЛР8 из results/summary.csv, by_type.csv, models.csv -> results/chart_*.png. Запуск: python src/analyze_lab8.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"
BLUE, ORANGE, GREEN, GRAY = "#2a6f97", "#e07a1f", "#3a9d5d", "#8a8a8a"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
S = pd.read_csv(RES / "summary.csv", index_col=0, encoding="utf-8-sig")
T = pd.read_csv(RES / "by_type.csv", index_col=0, encoding="utf-8-sig")
M = pd.read_csv(RES / "models.csv", index_col=0, encoding="utf-8-sig")

# 1. top-k: качество поиска и ответа
ks = list(S.index)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
x = np.arange(len(ks))
w = 0.2
series = [("Recall@k", S["Recall@k"], BLUE), ("MRR", S["MRR"], GRAY), ("Оценка ответа / 10", S["score10"] / 10, ORANGE), ("Корректные отказы", S["refusal_correct_pct"] / 100, GREEN)]
for i, (name, vals, col) in enumerate(series):
    b = ax.bar(x + (i - 1.5) * w, vals, w, label=name, color=col)
    ax.bar_label(b, fmt="%.2f", fontsize=7.5)
ax.set_xticks(x, ks)
ax.set_ylim(0, 1.2)
ax.legend(ncol=4, frameon=False, fontsize=8, loc="upper center")
ax.set_title("Влияние top-k на поиск и ответ (17 вопросов, Qwen2.5-3B)")
fig.tight_layout()
fig.savefig(RES / "chart_topk.png", dpi=200)
plt.close(fig)

# 2. время и размер контекста
fig, ax = plt.subplots(figsize=(7.2, 3.4))
ax.bar(ks, S["t_retrieve_s"], color=BLUE, label="поиск (эмбеддинг запроса + top-k)")
ax.bar(ks, S["t_generate_s"], bottom=S["t_retrieve_s"], color=ORANGE, label="генерация ответа")
for i, k in enumerate(ks):
    ax.text(i, S["t_total_s"].iloc[i] + 0.6, f'{S["t_total_s"].iloc[i]:.1f} с\n{S["prompt_tokens"].iloc[i]:.0f} токенов', ha="center", fontsize=8)
ax.set_ylabel("среднее время на вопрос, с")
ax.set_ylim(0, S["t_total_s"].max() * 1.3)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("Время ответа и размер запроса к модели (токены)")
fig.tight_layout()
fig.savefig(RES / "chart_latency.png", dpi=200)
plt.close(fig)

# 3. по типам вопросов при k=4
fig, ax = plt.subplots(figsize=(7.2, 3.4))
types = [t for t in T.index if t != "ответа нет"]
x = np.arange(len(types))
b1 = ax.bar(x - 0.2, T.loc[types, "Recall@k"], 0.4, label="Recall@4", color=BLUE)
b2 = ax.bar(x + 0.2, T.loc[types, "score10"] / 10, 0.4, label="оценка ответа / 10", color=ORANGE)
ax.bar_label(b1, fmt="%.2f", fontsize=8)
ax.bar_label(b2, fmt="%.2f", fontsize=8)
ax.set_xticks(x, [f"{t}\n(n={int(T.loc[t, 'n_answerable'])})" for t in types])
ax.set_ylim(0, 1.2)
ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=8)
ax.set_title("Типы вопросов с ответом в базе, k = 4")
fig.tight_layout()
fig.savefig(RES / "chart_types.png", dpi=200)
plt.close(fig)

# 4. две модели на одном контексте
fig, ax = plt.subplots(figsize=(7.2, 3.4))
crit = [("corr", "корректность"), ("comp", "полнота"), ("ground", "опора на контекст"), ("cite", "цитирование")]
x = np.arange(len(crit))
for i, (m, col) in enumerate(zip(M.index, (BLUE, ORANGE))):
    b = ax.bar(x + (i - 0.5) * 0.36, [M.loc[m, c] / 2 for c, _ in crit], 0.36, label=m, color=col)
    ax.bar_label(b, fmt="%.2f", fontsize=8)
ax.set_xticks(x, [n for _, n in crit])
ax.set_ylim(0, 1.2)
ax.set_ylabel("средняя оценка критерия / 2")
ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=8)
ax.set_title("Две LLM на одном и том же контексте (k = 4, вопросы с ответом)")
fig.tight_layout()
fig.savefig(RES / "chart_models.png", dpi=200)
plt.close(fig)
# 5. схема архитектуры
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

fig, ax = plt.subplots(figsize=(9, 4.6))
ax.set_xlim(0, 9)
ax.set_ylim(0, 4.6)
ax.axis("off")


def box(x, y, text, col="#e8f1f8", w=1.9, h=0.8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08", fc=col, ec="#2a6f97", lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.8)
    return (x, y, w, h)


def arrow(p, q):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, lw=1.1, color="#444"))


ax.text(0.05, 4.35, "Индексация (один раз)", fontsize=8.5, fontweight="bold")
a = [box(0.05 + i * 2.2, 3.4, t) for i, t in enumerate(["Документы .md\n(разделы, access)", "ingest.py: фрагмент =\nраздел + метаданные", "Эмбеддинги фрагментов\nQwen3-Embedding-0.6B", "Индекс: матрица NumPy\n+ corpus.jsonl"])]
for i in range(3):
    arrow((a[i][0] + a[i][2], 3.8), (a[i + 1][0], 3.8))
ax.text(0.05, 3.05, "Запрос пользователя", fontsize=8.5, fontweight="bold")
b = [box(0.05 + i * 2.2, 2.1, t, col="#fdf0e2") for i, t in enumerate(["Вопрос + роль\nпользователя", "retrieve.py: эмбеддинг\nзапроса, фильтр прав\nдо ранжирования, top-k", "prompt.py: контекст\n[S1]…[Sk] + инструкция", "LLM (llama.cpp)\nQwen2.5-3B / Llama-3.2-3B"])]
for i in range(3):
    arrow((b[i][0] + b[i][2], 2.5), (b[i + 1][0], 2.5))
arrow((a[3][0] + 0.95, 3.4), (b[1][0] + 1.4, 2.9))
c = [box(6.65, 0.6, "Ответ модели", col="#eaf5ec"), box(4.45, 0.6, "rag.py: проверка ссылок [S#];\nисточники — из метаданных", col="#eaf5ec"), box(2.25, 0.6, "Журнал: runs.jsonl\n(вопрос, id фрагментов, ответ)", col="#eaf5ec")]
arrow((b[3][0] + 0.95, 2.1), (c[0][0] + 0.95, 1.4))
arrow((c[0][0], 1.0), (c[1][0] + c[1][2], 1.0))
arrow((c[1][0], 1.0), (c[2][0] + c[2][2], 1.0))
d = box(0.05, 0.6, "Выдача пользователю:\nответ + проверенные\nисточники", col="#eaf5ec")
arrow((c[2][0], 1.0), (d[0] + d[2], 1.0))
fig.tight_layout()
fig.savefig(RES / "chart_arch.png", dpi=200)
plt.close(fig)
print("charts ok")
