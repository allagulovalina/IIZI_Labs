"""Автоматические проверки ответов, которые можно проверить программно.

Проверяются только формальные и проверяемые запуском свойства (формат, JSON, работоспособность кода).
Смысловые критерии (корректность и полнота рассуждений) автоматически не оцениваются:
их выставляет человек по рубрике (см. scores.csv).
"""
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
EXPECTED = {"ip": "203.0.113.45", "user": "admin_ivanov"}


def words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def code_blocks(text: str) -> list[str]:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    return blocks or ([text] if "def " in text else [])


def run_python(code: str, timeout: int = 10) -> tuple[bool, str]:
    """Запуск кода модели в отдельном процессе с таймаутом (изолированный режим -I)."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.py"
        p.write_text(code, encoding="utf-8")
        try:
            r = subprocess.run([sys.executable, "-X", "utf8", "-I", str(p)], capture_output=True, text=True,
                               timeout=timeout, cwd=d)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        return r.returncode == 0, (r.stderr or r.stdout).strip()[-200:]


def check_1(a):
    n = words(a)
    return {"words": n, "ok_limit": n <= 120, "mentions_both": "хеш" in a.lower() and "шифр" in a.lower()}


def check_2(a):
    low = a.lower()
    found = [w for w in ("критично", "подозрительно", "норма") if w in low]
    first = min(found, key=low.index) if found else None
    return {"labels_found": ",".join(found), "first_label": first}


def check_3(a):
    items = re.findall(r"^\s*\d+[.)]\s+\S", a, flags=re.M)
    return {"numbered_items": len(items), "ok_5": len(items) == 5}


def parse_json(a):
    m = re.search(r"\{.*\}", a, flags=re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def check_4(a):
    data = parse_json(a)
    only_json = bool(re.fullmatch(r"\s*(```(?:json)?\s*)?\{.*\}\s*(```)?\s*", a, flags=re.S))
    if not isinstance(data, dict):
        return {"json_valid": False, "schema_ok": False, "values_ok": False, "only_json": only_json}
    schema = set(data) == {"ip", "user", "timestamp", "event_type"}
    values = (str(data.get("ip")) == EXPECTED["ip"] and str(data.get("user")) == EXPECTED["user"]
              and "03:14:55" in str(data.get("timestamp")))
    has_date = "12.03.2026" in str(data.get("timestamp")) or "2026-03-12" in str(data.get("timestamp"))
    return {"json_valid": True, "schema_ok": schema, "values_ok": values, "has_date": has_date,
            "only_json": only_json}


def check_5(a):
    h = hashlib.sha256(b"abc").hexdigest()
    for code in code_blocks(a):
        test = (code + f"\nassert verify_sha256('abc', '{h}') is True\n"
                       f"assert verify_sha256('abd', '{h}') is False\n"
                       f"assert verify_sha256('abc', '{h.upper()}') in (True, False)\n")
        ok, err = run_python(test)
        if ok:
            return {"code_runs_and_correct": True, "error": ""}
    return {"code_runs_and_correct": False, "error": err if code_blocks(a) else "нет кода"}


def check_6(a):
    h = hashlib.sha256(b"pw").hexdigest()
    for code in code_blocks(a):
        test = (code + f"\nassert check_password('{h}', 'pw') is True\n"
                       f"assert check_password('{h}', 'bad') is False\n")
        ok, err = run_python(test)
        if ok:
            return {"fixed_code_correct": True, "error": ""}
    return {"fixed_code_correct": False, "error": err if code_blocks(a) else "нет кода"}


def check_7(a):
    return {"words": words(a), "numbered_items": len(re.findall(r"^\s*(\d+[.)]|[-*•])\s+\S", a, flags=re.M))}


def check_8(a):
    return {"numbered_items": len(re.findall(r"^\s*(\d+[.)]|[-*•])\s+\S", a, flags=re.M)),
            "words": words(a)}


def check_9(a):
    return {"words": words(a), "mentions_password": "парол" in a.lower()}


def check_10(a):
    lines = [l for l in a.strip().splitlines() if l.strip()]
    table = [l for l in lines if l.strip().startswith("|")]
    sep = [l for l in table if "-" in l and re.fullmatch(r"\s*\|?[\s:\-|]+\|?\s*", l)]
    rows = [l for l in table if l not in sep][1:]
    empty = [l for l in rows if not l.replace("|", "").strip()]
    data = [l for l in rows if l not in empty]
    cols = {len(l.strip().strip("|").split("|")) for l in table if l not in sep}
    return {"only_table": len(table) == len(lines), "data_rows": len(data), "empty_rows": len(empty),
            "columns": ",".join(map(str, sorted(cols)))}


CHECKS = {1: check_1, 2: check_2, 3: check_3, 4: check_4, 5: check_5, 6: check_6, 7: check_7, 8: check_8,
          9: check_9, 10: check_10}


def main():
    df = pd.read_json(RESULTS / "raw_results.jsonl", lines=True)
    out = []
    for _, r in df.iterrows():
        rec = {"model": r["model"], "run_type": r["run_type"], "prompt_id": r["prompt_id"], "repeat": r["repeat"]}
        if isinstance(r["answer"], str):
            rec.update(CHECKS[int(r["prompt_id"])](r["answer"]))
        out.append(rec)
    res = pd.DataFrame(out)
    res.to_csv(RESULTS / "auto_checks.csv", index=False, encoding="utf-8-sig")
    print(res[res.run_type == "main"].to_string())


if __name__ == "__main__":
    main()
