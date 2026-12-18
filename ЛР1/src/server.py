"""Запуск и остановка локального llama-server (llama.cpp) для одной модели."""
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]            # ИИЗИ_Митрофанова
LLAMA_SERVER = ROOT / "_tools" / "llamacpp" / "llama-server.exe"
MODELS_DIR = ROOT / "_tools" / "models"

# Идентификатор модели в API (alias) -> файл GGUF
MODELS = {
    "qwen2.5-3b-instruct": MODELS_DIR / "qwen2.5-3b-instruct-q4_k_m.gguf",
    "llama-3.2-3b-instruct": MODELS_DIR / "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
}


class LlamaServer:
    def __init__(self, alias: str, port: int = 1234, ctx: int = 4096, threads: int = 4):
        self.alias, self.port = alias, port
        self.cmd = [str(LLAMA_SERVER), "-m", str(MODELS[alias]), "--alias", alias,
                    "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "-t", str(threads), "--jinja"]
        self.proc = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"      # 127.0.0.1, не localhost: быстрее соединение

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
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
