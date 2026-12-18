"""Автоматическая оценка ответов (шкала 0–2) по заранее заданным критериям.

classification — точная метка (2 — совпала, 0 — нет);
extraction     — JSON с 4 полями: 2 — все совпали, 1 — валиден и совпали ≥ 2 поля, 0 — иначе;
analysis       — «Риск: <уровень>. Действие: <текст>»: 2 — уровень в допустимом множестве и действие не пустое;
                 1 — уровень отличается от допустимого на одну ступень или действие пустое; 0 — формат/уровень не найдены;
code           — ответ, очищенный до латинских слов и цифр, совпадает с эталоном (регистр не важен).
"""
import json
import re

LEVELS = ["low", "medium", "high", "critical"]


def _json(text):
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.S)
    m = re.search(r"\{.*\}", s, flags=re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except Exception:
        return None


def score(case, text):
    """Вернуть (оценка 0–2, пояснение)."""
    t = case["type"]
    text = text or ""
    if t == "classification":
        words = re.findall(r"[a-z]+", text.lower())
        got = words[0] if words else ""
        return (2 if got == case["expected"] else 0), f"ответ: {got or '—'}"
    if t == "extraction":
        d = _json(text)
        if not isinstance(d, dict):
            return 0, "невалидный JSON"
        ok = [k for k, v in case["expected"].items() if str(d.get(k, "")).strip() == v]
        sc = 2 if len(ok) == 4 else 1 if len(ok) >= 2 else 0
        bad = [k for k in case["expected"] if k not in ok]
        return sc, "верно: " + (", ".join(ok) or "—") + ("; ошибки: " + ", ".join(bad) if bad else "")
    if t == "analysis":
        m = re.search(r"риск\s*:\s*\**\s*(low|medium|high|critical)", text.lower())
        if not m:
            return 0, "уровень риска не найден"
        lvl = m.group(1)
        act = re.search(r"действие\s*:\s*\**\s*(.{8,})", text, flags=re.I | re.S)
        exp = case["expected_risk"]
        dist = min(abs(LEVELS.index(lvl) - LEVELS.index(e)) for e in exp)
        sc = 2 if dist == 0 and act else 1 if dist <= 1 else 0
        if dist == 0 and not act:
            sc = 1
        return sc, f"риск {lvl}" + ("" if act else ", действие не найдено")
    if t == "code":
        got = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", text)]
        exp = [w.lower() for w in case["expected"]]
        return (2 if got == exp else 0), f"ответ: {' '.join(got) or '—'}"
    raise ValueError(t)
