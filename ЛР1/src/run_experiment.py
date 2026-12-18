"""Эксперимент ЛР1: одинаковый набор запросов для нескольких моделей.

Запуск локальных моделей (сервер поднимается и останавливается автоматически):
    python src/run_experiment.py

Запуск для внешнего OpenAI-совместимого API (ключ из .env):
    python src/run_experiment.py --external --base-url https://... --model имя
"""
import argparse
import csv
import json
import time
from pathlib import Path

from llm_client import ask_model, make_client
from prompts import PROMPTS, STABILITY_IDS, STABILITY_REPEATS, SYSTEM_PROMPT
from server import MODELS, LlamaServer

RESULTS = Path(__file__).resolve().parents[1] / "results"
FIELDS = ["model", "run_type", "prompt_id", "repeat", "latency", "completion_tokens", "prompt_tokens",
          "finish_reason", "attempts", "answer", "error"]


def one_call(client, model, run_type, prompt, repeat=0):
    row = {"model": model, "run_type": run_type, "prompt_id": prompt["id"], "repeat": repeat,
           "latency": None, "completion_tokens": None, "finish_reason": None, "attempts": None,
           "answer": None, "error": None}
    try:
        row.update(ask_model(client, model, prompt["text"], SYSTEM_PROMPT))
    except Exception as exc:                      # ошибка одного запроса не должна ронять эксперимент
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def run_model(client, model, rows):
    # Этап 1. Проверка подключения: один простой запрос; он же прогревает модель (первый вызов дольше).
    check = ask_model(client, model, "Скажи «связь есть» и назови свою модель одним предложением.", SYSTEM_PROMPT)
    check["model"] = model
    (RESULTS / f"connection_check_{model}.json").write_text(
        json.dumps(check, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[{model}] проверка подключения: {check['latency']} c -> {check['answer'][:80]!r}")

    # Этап 3. Основной прогон: 10 запросов
    for p in PROMPTS:
        r = one_call(client, model, "main", p)
        rows.append(r)
        print(f"[{model}] запрос {p['id']:>2}: {r['latency']} c, токенов {r['completion_tokens']}, "
              f"ошибка: {r['error']}")

    # Дополнительное задание: стабильность (выбранные запросы по 5 раз)
    for p in [x for x in PROMPTS if x["id"] in STABILITY_IDS]:
        for k in range(1, STABILITY_REPEATS + 1):
            r = one_call(client, model, "stability", p, repeat=k)
            rows.append(r)
            print(f"[{model}] стабильность, запрос {p['id']}, повтор {k}: {r['latency']} c")


def save(rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / "raw_results.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(RESULTS / "raw_results.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", action="store_true", help="не запускать llama-server, использовать --base-url")
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    rows, started = [], time.time()
    prev = RESULTS / "raw_results.jsonl"
    if prev.exists():       # сохранить результаты моделей, которые в этом запуске не перезапускаются
        run_now = {args.model} if args.external else set(args.models)
        for line in prev.read_text(encoding="utf-8").splitlines():
            old = json.loads(line)
            if old["model"] not in run_now:
                rows.append(old)
    if args.external:
        run_model(make_client(args.base_url), args.model, rows)
    else:
        for alias in args.models:               # по одной модели за раз: задержки не искажаются конкуренцией
            with LlamaServer(alias) as srv:
                run_model(make_client(srv.base_url), alias, rows)
            save(rows)
    save(rows)
    print(f"Готово за {time.time() - started:.0f} c. Записей: {len(rows)}")


if __name__ == "__main__":
    main()
