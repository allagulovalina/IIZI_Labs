"""ЛР2: параметры генерации и конфигурация LLM (локальная Qwen2.5-3B через llama-server).

Каждый вызов сразу дописывается в results/raw_results.jsonl вместе с фактическими параметрами.
Запуск: python src/run_lab2.py            (повторный запуск пропускает уже сделанные вызовы)
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "ЛР1" / "src"))      # переиспользуем LlamaServer из ЛР1
from openai import OpenAI, BadRequestError  # noqa: E402
from server import LlamaServer  # noqa: E402

from config import *  # noqa: E402,F401,F403

MODEL = "qwen2.5-3b-instruct"
OUT = HERE / "results" / "raw_results.jsonl"


def load_done():
    done = set()
    if OUT.exists():
        for line in OUT.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add(r["key"])
    return done


def call(client, key, experiment, system, prompt, params, extra=None):
    """params — только реально передаваемые параметры (temperature, top_p, max_tokens, seed)."""
    if key in DONE:
        return
    rec = {"key": key, "model": MODEL, "experiment": experiment, "params": params, "system_id": (extra or {}).get("system_id"),
           "repeat": (extra or {}).get("repeat"), "prompt_id": (extra or {}).get("prompt_id"),
           "latency_s": None, "answer": None, "finish_reason": None, "completion_tokens": None,
           "prompt_tokens": None, "error": None}
    kwargs = dict(model=MODEL, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
    kwargs.update({k: v for k, v in params.items() if k != "top_k"})
    t0 = time.perf_counter()
    try:
        resp = client.chat.completions.create(**kwargs)
        rec["latency_s"] = round(time.perf_counter() - t0, 3)
        ch = resp.choices[0]
        rec.update(answer=ch.message.content, finish_reason=ch.finish_reason,
                   completion_tokens=resp.usage.completion_tokens, prompt_tokens=resp.usage.prompt_tokens)
    except Exception as exc:                          # ошибка API фиксируется как результат, а не скрывается
        rec["latency_s"] = round(time.perf_counter() - t0, 3)
        rec["error"] = f"{type(exc).__name__}: {exc}"
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(key, rec["latency_s"], rec["completion_tokens"], rec["error"], flush=True)


def main():
    global DONE
    OUT.parent.mkdir(exist_ok=True)
    DONE = load_done()
    with LlamaServer(MODEL, port=1234, ctx=4096, threads=4) as srv:
        client = OpenAI(base_url=srv.base_url, api_key="not-needed", timeout=900, max_retries=0)
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.port}/props", timeout=10) as r:
            props = json.loads(r.read())
        (HERE / "results" / "server_defaults.json").write_text(
            json.dumps(props.get("default_generation_settings", props), ensure_ascii=False, indent=2), encoding="utf-8")

        # Этап 1: значения по умолчанию (параметры не передаются)
        for i, p in enumerate(BASE_PROMPTS, 1):
            call(client, f"base_{i}", "baseline", "Отвечай на запрос пользователя.", p, {}, {"prompt_id": i})

        # Проба неподдерживаемых/недопустимых значений: фиксируем реакцию API
        for name, val in PROBES:
            call(client, f"probe_{name}_{val}", "probe", "Отвечай кратко.", "Скажи «ok».",
                 {name: val, "max_tokens": 20}, {"prompt_id": 0})

        # Этап 2: system prompt, по 3 повтора на вариант
        for sid, sysmsg in SYSTEMS.items():
            for rep in range(1, SYS_REPEATS + 1):
                call(client, f"sys_{sid}_{rep}", "system_prompt", sysmsg, SYS_USER,
                     {"temperature": 0.7, "max_tokens": 700}, {"system_id": sid, "repeat": rep})

        # Этап 3: temperature
        for t in TEMPERATURES:
            for rep in range(1, TEMP_REPEATS + 1):
                call(client, f"temp_{t}_{rep}", "temperature", "Отвечай точно и по существу. Отвечай на русском языке.",
                     TEMP_USER, {"temperature": t, "max_tokens": 500}, {"repeat": rep})

        # Этап 4: ограничение длины
        for lim in LENGTH_LIMITS:
            call(client, f"len_{lim}", "length", "Отвечай точно и по существу. Отвечай на русском языке.", LEN_USER,
                 {"temperature": 0.7, "max_tokens": lim}, {})

        # Этап 5: рекомендуемая конфигурация, проверка устойчивости на 5 повторах x 2 события
        for j, ev in enumerate(FINAL_EVENTS, 1):
            for rep in range(1, FINAL_REPEATS + 1):
                call(client, f"final_{j}_{rep}", "final_config", FINAL_SYSTEM, ev,
                     FINAL_PARAMS, {"repeat": rep, "prompt_id": j})

        # Этап 5б: версия 2 конфигурации (после анализа версии 1)
        for j, ev in enumerate(FINAL_EVENTS, 1):
            for rep in range(1, FINAL_REPEATS + 1):
                call(client, f"final2_{j}_{rep}", "final_config_v2", FINAL_SYSTEM_V2, ev,
                     FINAL_PARAMS, {"repeat": rep, "prompt_id": j})

        # Дополнительно: top_p при фиксированной temperature
        for tp in TOP_PS:
            for rep in range(1, TOPP_REPEATS + 1):
                call(client, f"topp_{tp}_{rep}", "top_p", "Отвечай точно и по существу. Отвечай на русском языке.",
                     TEMP_USER, {"temperature": 0.7, "top_p": tp, "max_tokens": 500}, {"repeat": rep})

        # Дополнительно: seed
        for rep in range(1, SEED_REPEATS + 1):
            call(client, f"seed_{rep}", "seed", "Отвечай точно и по существу. Отвечай на русском языке.",
                 TEMP_USER, {"temperature": 0.7, "seed": 42, "max_tokens": 500}, {"repeat": rep})


if __name__ == "__main__":
    main()
