"""Схема архитектуры с границами доверия. Запуск: python docs/architecture.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

fig, ax = plt.subplots(figsize=(10, 6), dpi=160)
ax.set_xlim(0, 100)
ax.set_ylim(0, 66)
ax.axis("off")


def box(x, y, w, h, text, face="#ffffff", edge="#4a4a48"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4", facecolor=face, edgecolor=edge, linewidth=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=9.5)


def arrow(a, b, text="", offset=(0, 1.4)):
    ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "color": "#4a4a48"})
    ax.text((a[0] + b[0]) / 2 + offset[0], (a[1] + b[1]) / 2 + offset[1], text, ha="center", fontsize=8)


def zone(x, y, w, h, title, color):
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=False, edgecolor=color, linestyle="--", linewidth=1.4))
    ax.text(x + 1, y + h - 2.2, title, fontsize=9, color="#222222", fontweight="bold")


zone(24, 3, 50, 61, "Доверенная зона: код приложения", "#257de0")
zone(77, 3, 22, 61, "Недоверенные данные", "#f47230")
box(2, 30, 17, 9, "Аналитик\n(запрос)")
box(30, 49, 38, 8, "app.py: роль и подразделение,\ntrace_id, журнал")
box(30, 34, 38, 9, "workflow: порядок шагов,\nпроверка ответа, уведомление")
box(30, 19, 38, 9, "tools: права, аргументы, tenant\n(только чтение и черновик)")
box(30, 6, 38, 7, "model_client: llama.cpp, 127.0.0.1")
box(80, 44, 16, 9, "Описания\nинцидентов", "#fdeee5", "#f47230")
box(80, 29, 16, 9, "Регламенты,\nIOC", "#fdeee5", "#f47230")
box(80, 7, 16, 9, "Ответ\nмодели", "#fdeee5", "#f47230")
arrow((19.6, 35), (29.4, 52), "запрос", (-3, 0))
arrow((49, 48.6), (49, 43.6), "")
arrow((49, 33.6), (49, 28.6), "вызов инструмента", (11, -0.5))
arrow((79.4, 48), (68.6, 25), "чтение", (3, 4))
arrow((79.4, 33), (68.6, 23), "")
arrow((34, 33.6), (34, 13.6), "")
ax.text(32.5, 16, "данные в блоке <ДАННЫЕ>", fontsize=8)
arrow((68.6, 9.5), (79.4, 11), "генерация", (0, -3))
arrow((80, 16.5), (68.6, 34), "проверка", (4, -3))
arrow((29.4, 38), (19.6, 32), "ответ", (0, -3))
fig.tight_layout()
fig.savefig(Path(__file__).with_name("architecture.png"))
