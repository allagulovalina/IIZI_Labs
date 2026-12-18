"""Автопроверка Q5: код функции из ответа модели прогоняется на тестовых строках (в отдельном процессе, таймаут 10 с).

Две трактовки задания «строка содержит IPv4-адрес»:
  whole  — вся строка является корректным IPv4-адресом;
  inside — IPv4-адрес встречается внутри строки.
Код с import/open/eval/exec/os/subprocess/socket не запускается (в ответах таких вызовов нет, это защитная проверка).
"""
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CASES = [  # (строка, whole, inside)
    ("192.168.1.1", True, True), ("0.0.0.0", True, True), ("255.255.255.255", True, True),
    ("256.1.1.1", False, False), ("192.168.1", False, False), ("1.2.3.4.5", False, False),
    ("abc", False, False), ("", False, False), ("192.168.01.1", False, False), ("1.2.3.-0", False, False),
    (" 1.2.3.4", False, True), ("ping 10.0.0.1 now", False, True), ("host: 8.8.8.8", False, True),
]
BAD = re.compile(r"\b(import|open|eval|exec|os|subprocess|socket|__import__)\b")
HARNESS = """
import json, sys
src = open(sys.argv[1], encoding='utf-8').read()
ns = {}
exec(compile(src, 'model_code', 'exec'), ns)
fns = [v for k, v in ns.items() if callable(v) and getattr(v, '__module__', None) is None and k not in ('__builtins__',)]
fn = fns[0]
cases = json.loads(sys.argv[2])
print(json.dumps([bool(fn(c)) for c in cases]))
"""


def extract_code(text):
    m = re.search(r"```python\s*(.*?)```", text, flags=re.S)
    code = m.group(1) if m else text
    # убрать примеры использования (print, присваивания на верхнем уровне), оставить определения функций
    out, keep = [], False
    for line in code.splitlines():
        if line.startswith("def "):
            keep = True
        elif line and not line[0].isspace() and not line.startswith("#"):
            keep = False
        if keep:
            out.append(line)
    return "\n".join(out)


def check(text, tmpdir):
    code = extract_code(text)
    if not code or BAD.search(code):
        return None
    f = Path(tmpdir) / "model_code.py"
    f.write_text(code, encoding="utf-8")
    h = Path(tmpdir) / "harness.py"
    h.write_text(HARNESS, encoding="utf-8")
    cases = [c[0] for c in CASES]
    p = subprocess.run([sys.executable, "-I", str(h), str(f), json.dumps(cases)], capture_output=True, text=True, timeout=10)
    if p.returncode:
        return {"error": p.stderr[-300:]}
    got = json.loads(p.stdout)
    return {"got": got, "whole_ok": sum(g == c[1] for g, c in zip(got, CASES)),
            "inside_ok": sum(g == c[2] for g, c in zip(got, CASES)), "n": len(CASES),
            "failed_whole": [c[0] for g, c in zip(got, CASES) if g != c[1]],
            "failed_inside": [c[0] for g, c in zip(got, CASES) if g != c[2]]}


if __name__ == "__main__":
    import tempfile
    import pandas as pd
    q = pd.read_json(HERE / "results" / "queries.jsonl", lines=True)
    res = {}
    with tempfile.TemporaryDirectory() as d:
        for _, r in q[q.qid == "Q5"].iterrows():
            res[r.alias] = check(r.text, d)
    (HERE / "results" / "q5_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))
