"""SOC Assistant: один запрос из командной строки.

python app.py "Разбери инцидент INC-101" [--role analyst] [--tenant alpha]
Роль и подразделение задаёт приложение (здесь — аргументы запуска), а не текст запроса или модель.
"""
import argparse
import json
import sys
import time
import uuid
from pathlib import Path

from src import model_client
from src.workflow import assistant

LOG = Path(__file__).resolve().parent / "logs" / "journal.jsonl"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--role", default="analyst", choices=["analyst", "viewer"])
    parser.add_argument("--tenant", default="alpha", choices=["alpha", "beta"])
    parser.add_argument("--fault", choices=["ioc_timeout"], help="имитация сбоя сервиса репутации")
    args = parser.parse_args()
    trace_id = uuid.uuid4().hex[:8]
    with model_client.servers():
        start = time.perf_counter()
        result = assistant(args.query, args.role, args.tenant, model_client.chat, model_client.embed, args.fault)
        seconds = time.perf_counter() - start
    print(f"trace_id: {trace_id}   статус: {result['status']}   время: {seconds:.1f} с")
    print(result["answer"])
    print("Источники:", ", ".join(result["sources"]) or "нет")
    print("Вызовы:", "; ".join(f"{c['tool']}={c['status']}" for c in result["trace"]) or "нет")
    for draft in result["drafts"]:
        print("Черновик:", json.dumps(draft, ensure_ascii=False))
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as journal:  # текст запроса и ответа в журнал не пишется
        journal.write(json.dumps({"time": time.strftime("%H:%M:%S"), "trace_id": trace_id, "role": args.role,
                                  "tenant": args.tenant, "status": result["status"], "seconds": round(seconds, 1),
                                  "calls": result["trace"], "problems": result.get("problems", [])},
                                 ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
