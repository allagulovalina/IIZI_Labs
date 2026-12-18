"""Дополнительное задание: простое правило маршрутизации между локальной и облачной моделью.

Решение принимает независимый программный слой (регулярные выражения и поля задачи), а не сама LLM.
Запуск демонстрации на 20 тестах: python src/router.py  -> results/router_demo.json
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

# Признаки данных, которые нельзя отправлять наружу без обезличивания (упрощённый набор для учебной демонстрации)
SENSITIVE = {
    "внутренний IP": r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b",
    "логин пользователя": r"\b[a-z]\.[a-z]{3,}\b|\bsvc-[a-z]+\b",
    "имя узла": r"\b(?:WS|SRV)-\d+\b",
    "номер заявки": r"\bCHG-\d+\b",
    "e-mail": r"\b[\w.+-]+@[\w-]+\.[\w.]+\b",
    "секрет": r"(?i)\b(password|пароль|token|токен|api[_ -]?key|ключ)\b\s*[:=]",
}


def find_sensitive(text):
    return [name for name, rx in SENSITIVE.items() if re.search(rx, text)]


def choose_backend(task):
    """task: {'text': str, 'confidentiality': 'low|high', 'complexity': 'low|high'} -> (backend, причина)."""
    found = find_sensitive(task["text"])
    if found:
        return "local", "обнаружены признаки: " + ", ".join(found)
    if task.get("confidentiality") == "high":
        return "local", "высокая конфиденциальность"
    if task.get("complexity") == "high":
        return "cloud", "сложная задача без чувствительных данных"
    return "local", "по умолчанию — локально"


if __name__ == "__main__":
    cases = json.loads((HERE / "data" / "test_cases.json").read_text(encoding="utf-8"))
    out = []
    for c in cases:
        be, why = choose_backend({"text": c["prompt"], "confidentiality": "low", "complexity": "high" if c["type"] == "code" else "low"})
        out.append({"id": c["id"], "type": c["type"], "backend": be, "reason": why})
    (HERE / "results" / "router_demo.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for be in ("local", "cloud"):
        print(be, [o["id"] for o in out if o["backend"] == be])
    extra = [{"text": "Объясни, что такое SQL-инъекция.", "confidentiality": "low", "complexity": "high"},
             {"text": "Проанализируй журнал: пользователь i.petrova вошёл с 10.0.4.21", "confidentiality": "low", "complexity": "high"},
             {"text": "Сводка по политике паролей компании", "confidentiality": "high", "complexity": "high"}]
    for t in extra:
        print(choose_backend(t), "|", t["text"])
