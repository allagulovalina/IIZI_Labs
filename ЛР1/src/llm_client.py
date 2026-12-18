"""Единый клиент к OpenAI-совместимым API (локальный llama-server и облачные сервисы).

Модель переключается одной строкой конфигурации (файл .env или аргументы командной строки).
Ключ API читается из окружения и в код не попадает.
"""
import os
import time

from dotenv import load_dotenv
from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError, InternalServerError

load_dotenv()

TEMPERATURE = 0.7
MAX_TOKENS = 700
MAX_ATTEMPTS = 3          # повтор при временной сетевой ошибке
REQUEST_TIMEOUT = 600.0   # секунд; на CPU длинный ответ идёт минуту и больше


def make_client(base_url: str | None = None, api_key: str | None = None) -> OpenAI:
    base_url = base_url or os.getenv("LLM_BASE_URL")
    api_key = api_key or os.getenv("LLM_API_KEY") or "not-needed"  # локальному серверу ключ не нужен
    return OpenAI(base_url=base_url, api_key=api_key, timeout=REQUEST_TIMEOUT, max_retries=0)


def ask_model(client: OpenAI, model: str, prompt: str, system: str, seed: int | None = None) -> dict:
    """Один запрос. Возвращает ответ, задержку и служебные поля. Ошибки пробрасываются после MAX_ATTEMPTS."""
    last_exc = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.perf_counter()
        try:
            kwargs = dict(
                model=model,
                messages=[{"role": "system", "content": system},
                          {"role": "user", "content": prompt}],
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
            )
            if seed is not None:
                kwargs["seed"] = seed
            resp = client.chat.completions.create(**kwargs)
            elapsed = time.perf_counter() - started
            choice = resp.choices[0]
            usage = resp.usage
            return {
                "answer": choice.message.content,
                "latency": round(elapsed, 3),
                "finish_reason": choice.finish_reason,
                "completion_tokens": getattr(usage, "completion_tokens", None),
                "prompt_tokens": getattr(usage, "prompt_tokens", None),
                "attempts": attempt,
            }
        except (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError) as exc:
            last_exc = exc
            time.sleep(2 * attempt)
    raise last_exc
