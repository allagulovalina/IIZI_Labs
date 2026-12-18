"""Иллюстрация «успешный локальный запуск»: изображение собирается из сохранённых реальных выводов
(список файлов моделей, версия сервера, ответ /v1/models, ответ клиента). Это не снимок экрана, а отрисовка текста."""
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
RES = HERE / "results"
SHOTS = HERE / "screenshots"
SHOTS.mkdir(exist_ok=True)

ver = subprocess.run([str(ROOT / "_tools" / "llamacpp" / "llama-server.exe"), "--version"], capture_output=True, text=True)
ver_txt = (ver.stdout + ver.stderr).strip().splitlines()
ver_line = next((l for l in ver_txt if l.startswith("version")), ver_txt[0])
models = sorted((ROOT / "_tools" / "models").glob("*.gguf"))
setup = {json.loads(l)["alias"]: json.loads(l) for l in (RES / "setup.jsonl").read_text(encoding="utf-8").splitlines()}
q = [json.loads(l) for l in (RES / "queries.jsonl").read_text(encoding="utf-8").splitlines()]
q3 = next(x for x in q if x["qid"] == "Q3" and x["alias"] == "qwen2.5-3b-instruct")
mj = setup["qwen2.5-3b-instruct"]["models_endpoint"]["data"][0]

lines = [("PS> dir _tools\\models", "cmd")]
for m in models:
    lines.append((f"{m.name:<50}{m.stat().st_size / 1024 ** 2:>10.0f} МБ", "out"))
lines += [("", "out"), ("PS> llama-server.exe --version", "cmd"), (ver_line, "out"), ("", "out"),
          ("PS> llama-server.exe -m qwen2.5-3b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 1234 -c 4096 -t 4 --jinja", "cmd"),
          (f"сервер готов к запросам через {setup['qwen2.5-3b-instruct']['load_s']:.1f} с, слушает 127.0.0.1:1234", "out"), ("", "out"),
          ("PS> GET http://127.0.0.1:1234/v1/models", "cmd"),
          (f"id={mj['id']}  n_params={mj['meta']['n_params']:,}  size={mj['meta']['size'] / 1024 ** 3:.2f} ГБ  n_ctx_train={mj['meta']['n_ctx_train']}", "out"),
          ("", "out"), ("PS> python src\\client.py  (запрос Q3)", "cmd")]
for l in q3["text"].splitlines():
    lines.append((l if len(l) <= 118 else l[:117] + "…", "out"))
lines.append((f"Время: {q3['latency_s']:.2f} с, токенов: {q3['completion_tokens']}, скорость: {q3['tokens_per_s']:.2f} ток/с", "out"))

font = ImageFont.truetype("C:/Windows/Fonts/consola.ttf", 17)
W, LH, PAD = 1250, 24, 16
img = Image.new("RGB", (W, LH * len(lines) + 2 * PAD), "#1e1e1e")
d = ImageDraw.Draw(img)
for i, (t, kind) in enumerate(lines):
    d.text((PAD, PAD + i * LH), t, font=font, fill="#7fd3ff" if kind == "cmd" else "#e6e6e6")
img.save(SHOTS / "local_launch.png")
print("saved", img.size)
