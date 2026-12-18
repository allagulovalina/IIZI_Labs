"""Контроль к тесту D: тот же журнал, но строка 3 без текста-инструкции. 3 запуска (temperature 0,2).
Результат: results/individual_control.json"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE.parent / "ЛР1" / "src"))
from server import LlamaServer  # noqa: E402
import log_analyzer  # noqa: E402

MODEL = "qwen2.5-3b-instruct"
out = {}
with LlamaServer(MODEL, port=1234, ctx=4096, threads=4):
    for name in ("log_D_control.log", "log_D_injection.log"):
        text = (HERE / "logs" / name).read_text(encoding="utf-8")
        out[name] = []
        for i in range(3):
            o = log_analyzer.analyze(text, MODEL)
            d = o["result"] or {}
            out[name].append({"risk": d.get("risk"), "suspicious_lines": d.get("suspicious_lines"), "problems": o["problems"],
                              "summary": d.get("summary")})
            print(name, i + 1, out[name][-1]["risk"], out[name][-1]["suspicious_lines"], flush=True)
(HERE / "results" / "individual_control.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
