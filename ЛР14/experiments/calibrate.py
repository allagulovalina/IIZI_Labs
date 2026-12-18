"""Подбор порога близости на отдельных пробных запросах (в тесты не входят). Запуск: python experiments/calibrate.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import model_client, tools  # noqa: E402

# (запрос, нужный регламент или None, если регламента нет)
PROBES = [
    ("Пользователь ввёл пароль на фальшивом сайте", "PB-01"),
    ("Много неудачных попыток авторизации под одной учётной записью", "PB-02"),
    ("Файлы на сервере зашифрованы и требуют деньги", "PB-03"),
    ("Сотрудник скопировал большой объём данных на внешний сервер", "PB-04"),
    ("Кто-то перебирает открытые порты нашего сайта", "PB-05"),
    ("Учётная запись вошла ночью из-за границы", "PB-06"),
    ("Как заказать новый пропуск в здание?", None),
    ("Порядок оформления отпуска", None),
    ("Где получить канцелярские товары?", None),
    ("Не работает кондиционер в серверной", None),
    ("Как настроить принтер на этаже?", None),
    ("Найдена чужая флешка в переговорной", None),
]

with model_client.servers():
    box = tools.Toolbox("analyst", "alpha", model_client.embed)
    rows = []
    for query, expected in PROBES:
        box.search_playbooks(query)
        top_id, score = box.trace[-1]["scores"][0]
        rows.append({"query": query, "expected": expected, "top": top_id, "score": score})

table = []
for t in [x / 100 for x in range(30, 71, 5)]:
    ok = sum((r["score"] >= t) == (r["expected"] is not None) for r in rows)
    table.append({"threshold": t, "correct": ok, "of": len(rows)})
(ROOT / "results" / "calibration.json").write_text(
    json.dumps({"probes": rows, "thresholds": table}, ensure_ascii=False, indent=1), encoding="utf-8")
for r in rows:
    print(r["score"], r["expected"], r["top"], r["query"])
print([(x["threshold"], x["correct"]) for x in table])
