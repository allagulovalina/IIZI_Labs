"""Локальная LLM: запуск llama-server (llama.cpp) и клиент чата. Поставщик вынесен сюда, RAG-логика от него не зависит (rag.py получает функцию chat)."""
import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]                    # ИИЗИ_Митрофанова
LLAMA_SERVER = ROOT / "_tools" / "llamacpp" / "llama-server.exe"
MODELS = {
    "qwen2.5-3b-instruct": ROOT / "_tools" / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf",
    "llama-3.2-3b-instruct": ROOT / "_tools" / "models" / "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
}
PORT = 1234


class LlamaServer:
    def __init__(self, alias, port=PORT, ctx=4096, threads=4):
        self.alias, self.port = alias, port
        self.cmd = [str(LLAMA_SERVER), "-m", str(MODELS[alias]), "--alias", alias, "--host", "127.0.0.1", "--port", str(port),
                    "-c", str(ctx), "-t", str(threads), "--jinja"]

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(180):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=2) as r:
                    if r.status == 200:
                        return self
            except Exception:
                time.sleep(1)
        self.__exit__()
        raise RuntimeError("llama-server не запустился за 180 с")

    def __exit__(self, *exc):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def make_chat(alias, port=PORT, temperature=0.0, max_tokens=300, seed=42):
    """Вернуть функцию chat(messages) -> {text, latency_s, prompt_tokens, completion_tokens, finish_reason}."""
    def chat(messages):
        body = {"model": alias, "messages": messages, "temperature": temperature, "max_tokens": max_tokens, "seed": seed, "stream": False}
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        d = json.loads(urllib.request.urlopen(req, timeout=900).read().decode("utf-8"))
        return {"text": d["choices"][0]["message"]["content"], "latency_s": time.perf_counter() - t0,
                "prompt_tokens": d["usage"]["prompt_tokens"], "completion_tokens": d["usage"]["completion_tokens"],
                "finish_reason": d["choices"][0]["finish_reason"]}
    return chat
