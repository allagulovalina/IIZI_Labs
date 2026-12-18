"""Единый клиент для локальной и облачной модели (OpenAI-совместимый /chat/completions) с потоковой выдачей для измерения TTFT.

Один и тот же код (urllib, SSE-разбор) используется для обеих моделей, чтобы накладные расходы клиента не отличались.
Секреты берутся из переменных окружения / файла .env (в .gitignore):
    GIGACHAT_CREDENTIALS, GIGACHAT_SCOPE, GIGACHAT_MODEL — облачный поставщик (GigaChat, ключ авторизации)
    LOCAL_BASE_URL                                       — локальный сервер (по умолчанию http://127.0.0.1:1234/v1)
Ключ и токен нигде не выводятся и не сохраняются в результатах.
"""
import json
import os
import ssl
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

SYSTEM = "Ты помощник аналитика ИБ. Отвечай точно и кратко на русском языке. Строго следуй формату ответа, указанному в задании."
PARAMS = {"temperature": 0.2, "max_tokens": 400}
LOCAL_MODEL = "qwen2.5-3b-instruct"

GIGACHAT_API = "https://gigachat.devices.sberbank.ru/api/v1"
GIGACHAT_OAUTH = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
CA_FILE = Path(__file__).resolve().parents[1] / "certs" / "russian_trusted_root_ca.cer"
_token = {}


def _ssl_context():
    """Проверка сертификата включена; добавлен российский корневой сертификат (certs/), системное хранилище не меняется."""
    ctx = ssl.create_default_context()
    ctx.load_verify_locations(str(CA_FILE))
    return ctx


def gigachat_token():
    """Получить (и кэшировать) токен доступа по ключу авторизации; токен живёт около 30 минут."""
    if _token and _token["expires_at_s"] - time.time() > 120:
        return _token["access_token"]
    req = urllib.request.Request(
        GIGACHAT_OAUTH, data=urllib.parse.urlencode({"scope": os.environ.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")}).encode(),
        headers={"Authorization": "Basic " + os.environ["GIGACHAT_CREDENTIALS"], "RqUID": str(uuid.uuid4()),
                 "Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"})
    with urllib.request.urlopen(req, context=_ssl_context(), timeout=30) as r:
        d = json.loads(r.read().decode())
    _token.update(access_token=d["access_token"], expires_at_s=d["expires_at"] / 1000)
    return _token["access_token"]


class Backend:
    """Адрес и способ авторизации одной модели."""
    def __init__(self, name, url, model, token_fn=None, ctx=None, stream_usage=True):
        self.name, self.url, self.model, self.token_fn, self.ctx, self.stream_usage = name, url, model, token_fn, ctx, stream_usage


def local_backend():
    base = os.getenv("LOCAL_BASE_URL", "http://127.0.0.1:1234/v1")
    return Backend("local", base + "/chat/completions", LOCAL_MODEL)


def cloud_backend():
    return Backend("cloud", GIGACHAT_API + "/chat/completions", os.environ["GIGACHAT_MODEL"], token_fn=gigachat_token,
                   ctx=_ssl_context(), stream_usage=False)


def ask(be, prompt, system=SYSTEM, params=None):
    """Один запрос в потоковом режиме. Возвращает текст и измерения (время в секундах)."""
    p = dict(PARAMS, **(params or {}))
    body = {"model": be.model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": True, **p}
    if be.stream_usage:
        body["stream_options"] = {"include_usage": True}
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if be.token_fn:
        headers["Authorization"] = "Bearer " + be.token_fn()
    req = urllib.request.Request(be.url, data=json.dumps(body).encode("utf-8"), headers=headers)
    t0 = time.perf_counter()
    t_first = t_any = None
    parts, usage, finish = [], None, None
    n_chunks = 0
    with urllib.request.urlopen(req, context=be.ctx, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ch = json.loads(data)
            if ch.get("usage"):
                usage = ch["usage"]
            for c in ch.get("choices") or []:
                d = c.get("delta") or {}
                if (d.get("content") or d.get("reasoning_content")) and t_any is None:
                    t_any = time.perf_counter()
                if d.get("content"):
                    if t_first is None:
                        t_first = time.perf_counter()
                    parts.append(d["content"])
                    n_chunks += 1
                if c.get("finish_reason"):
                    finish = c["finish_reason"]
    t1 = time.perf_counter()
    ct = usage.get("completion_tokens") if usage else None
    gen_s = (t1 - t_first) if t_first else None
    return {"text": "".join(parts), "latency_s": round(t1 - t0, 3),
            "ttft_s": round(t_first - t0, 3) if t_first else None,
            "ttft_any_s": round(t_any - t0, 3) if t_any else None,
            "prompt_tokens": usage.get("prompt_tokens") if usage else None, "completion_tokens": ct,
            "tokens_per_s": round((ct - 1) / gen_s, 2) if ct and ct > 1 and gen_s and gen_s > 0 else None,
            "overall_tokens_per_s": round(ct / (t1 - t0), 2) if ct else None,
            "n_chunks": n_chunks, "finish_reason": finish}
