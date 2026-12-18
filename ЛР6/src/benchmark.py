"""Стенд ЛР6: одинаковый набор запросов на локальной и облачной модели.

    python src/benchmark.py local      # поднимает llama-server сам, замеряет ресурсы
    python src/benchmark.py cloud      # нужен .env (CLOUD_BASE_URL, CLOUD_MODEL, CLOUD_API_KEY)
Этапы: main (20 тестов), repeat (5 тестов x 3 повтора), conc (1/2/4 параллельных запроса).
Результаты дописываются в results/raw_results.jsonl; выполненные ключи пропускаются.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE.parent / "ЛР5" / "src"))
sys.path.insert(0, str(HERE.parent / "ЛР1" / "src"))
import providers  # noqa: E402

RES = HERE / "results"
RES.mkdir(exist_ok=True)
OUT = RES / "raw_results.jsonl"
CASES = json.loads((HERE / "data" / "test_cases.json").read_text(encoding="utf-8"))
REPEAT_IDS = ["C5", "E3", "A3", "A4", "K5"]      # зафиксировано до запуска
REPEATS = 3
CONC_PROMPT = "Назови три основных признака фишингового письма. Ответ — три коротких пункта."
CONC_PARAMS = {"max_tokens": 80}
CONC_LEVELS = [1, 2, 4]


def done():
    return {json.loads(l)["key"] for l in OUT.read_text(encoding="utf-8").splitlines()} if OUT.exists() else set()


def append(rec):
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def call(be, key, stage, prompt, extra=None, params=None):
    backend, model = be.name, be.model
    rec = {"key": key, "backend": backend, "model": model, "stage": stage, "ts": datetime.now().isoformat(timespec="seconds"),
           "params": dict(providers.PARAMS, **(params or {})), "error": None}
    rec.update(extra or {})
    try:
        rec.update(providers.ask(be, prompt, params=params))
    except Exception as exc:                                   # ошибка не скрывается, а пишется в результат
        rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    append(rec)
    print(key, rec.get("latency_s"), rec.get("ttft_s"), rec.get("completion_tokens"), rec["error"], flush=True)
    return rec


def run_stages(be):
    backend, model = be.name, be.model
    d = done()
    for c in CASES:
        k = f"{backend}_main_{c['id']}"
        if k not in d:
            call(be, k, "main", c["prompt"], {"test_id": c["id"], "type": c["type"], "run": 1})
    for tid in REPEAT_IDS:
        c = next(x for x in CASES if x["id"] == tid)
        for r in range(2, REPEATS + 2):
            k = f"{backend}_rep_{tid}_{r}"
            if k not in d:
                call(be, k, "repeat", c["prompt"], {"test_id": tid, "type": c["type"], "run": r})
    for n in CONC_LEVELS:
        k = f"{backend}_conc_{n}"
        if k in d:
            continue
        t0 = time.perf_counter()
        with ThreadPoolExecutor(n) as ex:
            futs = [ex.submit(providers.ask, be, CONC_PROMPT, params=CONC_PARAMS) for _ in range(n)]
            res, errs = [], []
            for f in futs:
                try:
                    res.append(f.result())
                except Exception as exc:
                    errs.append(f"{type(exc).__name__}: {str(exc)[:200]}")
        wall = time.perf_counter() - t0
        append({"key": k, "backend": backend, "model": model, "stage": "conc", "parallel": n, "wall_s": round(wall, 3),
                "ok": len(res), "errors": errs, "completion_tokens": sum(r["completion_tokens"] or 0 for r in res),
                "latencies": [r["latency_s"] for r in res], "ts": datetime.now().isoformat(timespec="seconds")})
        print(k, round(wall, 2), len(res), errs, flush=True)


def main_local():
    import sysmon
    from server import LLAMA_SERVER, MODELS
    alias = providers.LOCAL_MODEL
    before = sysmon.idle_snapshot(None)
    cmd = [str(LLAMA_SERVER), "-m", str(MODELS[alias]), "--alias", alias, "--host", "127.0.0.1", "--port", "1234",
           "-c", "4096", "-t", "4", "--jinja"]
    import urllib.request
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.perf_counter()
        while True:
            try:
                with urllib.request.urlopen("http://127.0.0.1:1234/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
            if time.perf_counter() - t0 > 240:
                raise RuntimeError("сервер не запустился")
        time.sleep(2)
        smp = sysmon.Sampler(proc.pid)
        smp.start()
        run_stages(providers.local_backend())
        vals = smp.stop()
        rp = RES / "local_resources.json"
        rp.write_text(json.dumps({"before": before, "mean": sysmon.mean_of(vals), "max": sysmon.max_of(vals), "n_samples": len(vals)},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def main_cloud():
    run_stages(providers.cloud_backend())


if __name__ == "__main__":
    {"local": main_local, "cloud": main_cloud}[sys.argv[1]]()
