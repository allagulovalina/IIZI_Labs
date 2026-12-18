"""Локальная модель эмбеддингов: Qwen3-Embedding-0.6B (GGUF, Q8_0) через llama-server --embedding (OpenAI-совместимый /v1/embeddings).
Адрес 127.0.0.1, данные не покидают компьютер. Вместо sentence-transformers из методички (чтобы не ставить torch)."""
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]                    # ИИЗИ_Митрофанова
SERVER = ROOT / "_tools" / "llamacpp" / "llama-server.exe"
MODEL_FILE = ROOT / "_tools" / "models" / "Qwen3-Embedding-0.6B-Q8_0.gguf"
PORT = 1235
ALIAS = "qwen3-embedding-0.6b"
INSTRUCTION = "Instruct: Given a question about corporate information security rules, retrieve the policy passage that answers it\nQuery:"


class EmbServer:
    def __enter__(self):
        self.proc = subprocess.Popen([str(SERVER), "-m", str(MODEL_FILE), "--embedding", "--host", "127.0.0.1", "--port", str(PORT),
                                      "-c", "4096", "-b", "2048", "-ub", "2048", "-t", "4", "--alias", ALIAS],
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t0 = time.time()
        while True:
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
                break
            except Exception:
                if time.time() - t0 > 120:
                    self.proc.kill()
                    raise RuntimeError("llama-server (embeddings) не запустился")
                time.sleep(0.3)
        self.start_s = time.time() - t0
        self.tokens = 0
        self.embed(["прогрев"])                               # первый вызов не учитывается в замерах
        return self

    def __exit__(self, *exc):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def embed(self, texts, batch=8):
        """Вернуть нормированные эмбеддинги (N x D)."""
        out = []
        for i in range(0, len(texts), batch):
            req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/embeddings", headers={"Content-Type": "application/json"},
                                         data=json.dumps({"input": texts[i:i + batch], "model": ALIAS}).encode("utf-8"))
            d = json.loads(urllib.request.urlopen(req, timeout=300).read().decode("utf-8"))
            self.tokens += d.get("usage", {}).get("prompt_tokens", 0)
            out += [x["embedding"] for x in d["data"]]
        E = np.array(out, dtype=np.float32)
        return E / np.linalg.norm(E, axis=1, keepdims=True)

    def info(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
            meta = json.loads(r.read().decode())["data"][0].get("meta", {})
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props", timeout=5) as r:
            props = json.loads(r.read().decode())
        return {"model_file": MODEL_FILE.name, "dim": meta.get("n_embd"), "n_params": meta.get("n_params"), "ftype": meta.get("ftype"),
                "n_ctx_train": meta.get("n_ctx_train"), "build_info": props.get("build_info"), "start_s": round(self.start_s, 2)}
