"""Клиент локальных моделей llama.cpp (только 127.0.0.1) и их запуск."""
import json
import os
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[2] / "_tools"
SERVER = Path(os.environ.get("LLAMA_SERVER", TOOLS / "llamacpp" / "llama-server.exe"))
LLM_FILE = Path(os.environ.get("LLM_MODEL", TOOLS / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"))
EMB_FILE = Path(os.environ.get("EMB_MODEL", TOOLS / "models" / "Qwen3-Embedding-0.6B-Q8_0.gguf"))
LLM_PORT, EMB_PORT = 1234, 1235


def _post(port, path, body, timeout=900):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def alive(port):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).close()
        return True
    except OSError:
        return False


@contextmanager
def servers():
    """Запускает недостающие серверы и по выходе останавливает только их."""
    started = []
    try:
        for port, model, extra in ((LLM_PORT, LLM_FILE, ["-c", "4096"]), (EMB_PORT, EMB_FILE, ["--embedding", "-c", "2048"])):
            if alive(port):
                continue
            proc = subprocess.Popen([str(SERVER), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-t", "4", *extra],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            started.append(proc)
            t0 = time.time()
            while not alive(port):
                if time.time() - t0 > 180 or proc.poll() is not None:
                    raise RuntimeError(f"llama-server на порту {port} не запустился")
                time.sleep(0.5)
        yield
    finally:
        for proc in started:
            proc.terminate()
            proc.wait(timeout=30)


def chat(system, user, temperature=0.0, max_tokens=350, seed=42):
    d = _post(LLM_PORT, "/v1/chat/completions", {
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature, "max_tokens": max_tokens, "seed": seed})
    return {"text": d["choices"][0]["message"]["content"].strip(), "tokens_in": d["usage"]["prompt_tokens"],
            "tokens_out": d["usage"]["completion_tokens"]}


def embed(texts):
    d = _post(EMB_PORT, "/v1/embeddings", {"input": texts}, timeout=300)
    vectors = []
    for item in d["data"]:
        v = item["embedding"]
        norm = sum(x * x for x in v) ** 0.5
        vectors.append([x / norm for x in v])
    return vectors
