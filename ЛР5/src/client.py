"""Клиент локальной модели ЛР5: HTTP-вызов API llama-server (OpenAI-совместимый /v1/chat/completions).

Используется только стандартная библиотека (urllib), без внешних пакетов.
Адрес по умолчанию — 127.0.0.1 (сервер слушает только локальный интерфейс).
"""
import json
import time
import urllib.request

URL = "http://127.0.0.1:1234/v1/chat/completions"


def chat(model, messages, temperature=0.2, max_tokens=400, url=URL, timeout=900, **extra):
    """Отправить запрос и вернуть текст, время и статистику генерации сервера."""
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, **extra}
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    tm = data.get("timings", {})
    usage = data.get("usage", {})
    return {
        "text": data["choices"][0]["message"]["content"],
        "finish_reason": data["choices"][0]["finish_reason"],
        "latency_s": round(dt, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_ms": tm.get("prompt_ms"),
        "predicted_ms": tm.get("predicted_ms"),
        "tokens_per_s": tm.get("predicted_per_second"),
    }


if __name__ == "__main__":
    import sys
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-3b-instruct"
    r = chat(model, [{"role": "user", "content": "Объясни принцип наименьших привилегий в ИБ."}], max_tokens=200)
    print(r["text"])
    print(f"Время: {r['latency_s']:.2f} с, токенов: {r['completion_tokens']}, скорость: {r['tokens_per_s']}")
