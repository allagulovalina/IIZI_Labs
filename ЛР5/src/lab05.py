"""ЛР5: локальный инференс. Запуск: python src/lab05.py <alias>   (qwen2.5-3b-instruct | llama-3.2-3b-instruct)

Этапы для модели: ресурсы до загрузки -> запуск сервера (время загрузки) -> ресурсы после загрузки ->
5 запусков одного запроса (первый отдельно; ресурсы во время генерации) -> 5 тестовых запросов ->
(только для первой модели) температуры 0 / 0,8 / 1,5 по 5 повторов.
Результаты дописываются в results/*.jsonl; выполненные вызовы пропускаются.
"""
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE.parent / "ЛР1" / "src"))
import client  # noqa: E402
import sysmon  # noqa: E402
from server import LLAMA_SERVER, MODELS  # noqa: E402

RES = HERE / "results"
RES.mkdir(exist_ok=True)
CTX, THREADS, PORT = 4096, 4, 1234

PERF_PROMPT = "Объясни принцип наименьших привилегий в ИБ."
PERF_PARAMS = {"temperature": 0.0, "max_tokens": 200}
SUMMARY_TEXT = ("Принцип наименьших привилегий означает, что пользователь, программа или служба получает только те права, "
                "которые необходимы для выполнения работы, и только на время, когда они нужны. Например, бухгалтеру не нужен "
                "доступ к исходному коду, а разработчику — к зарплатным ведомостям. Если учётная запись будет взломана, "
                "ущерб ограничится небольшим набором ресурсов. Для соблюдения принципа права назначают по ролям, "
                "периодически пересматривают и сразу отзывают при смене должности или увольнении. Привилегированные "
                "учётные записи используют только для администрирования, а не для повседневной работы.")
QUERIES = [
    ("Q1", "фактологический", "Объясни в 5 предложениях разницу между хэшированием и шифрованием."),
    ("Q2", "суммаризация", f"Суммаризируй следующий текст в 3 пунктах: {SUMMARY_TEXT}"),
    ("Q3", "классификация", "Определи категорию события: «пять неуспешных входов, затем успешный вход с нового IP». "
                            "Ответ: норма / подозрительно / инцидент и краткое объяснение."),
    ("Q4", "JSON", "Верни JSON с полями risk_level, reason, recommended_action для события: «Пользователь ночью скачал "
                   "3 ГБ файлов с файлового сервера и подключил USB-накопитель». Верни только JSON."),
    ("Q5", "код", "Напиши функцию Python, проверяющую, содержит ли строка IPv4-адрес."),
]
Q_PARAMS = {"temperature": 0.2, "max_tokens": 500}
CREATIVE = "Придумай название и слоган для корпоративного менеджера паролей. Ответ: одна строка."
TEMPS = [("низкая", 0.0), ("средняя", 0.8), ("высокая", 1.5)]
CREATIVE_N = 5
CREATIVE_MAX = 60


def append(name, rec):
    with open(RES / name, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def done(name):
    p = RES / name
    return {json.loads(l)["key"] for l in p.read_text(encoding="utf-8").splitlines()} if p.exists() else set()


def main(alias):
    model_file = MODELS[alias]
    size_gb = model_file.stat().st_size / 1024 ** 3
    print("до загрузки: измеряю покой...", flush=True)
    before = sysmon.idle_snapshot(None)
    cmd = [str(LLAMA_SERVER), "-m", str(model_file), "--alias", alias, "--host", "127.0.0.1", "--port", str(PORT),
           "-c", str(CTX), "-t", str(THREADS), "--jinja"]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while True:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.25)
            if time.perf_counter() - t0 > 240:
                raise RuntimeError("сервер не запустился")
        load_s = time.perf_counter() - t0
        print(f"сервер готов за {load_s:.1f} с", flush=True)
        time.sleep(2)
        after = sysmon.idle_snapshot(proc.pid)
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5) as r:
            models_json = json.loads(r.read().decode())
        props = {}
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/props", timeout=5) as r:
                props = json.loads(r.read().decode())
        except Exception:
            pass
        append("setup.jsonl", {"key": f"setup_{alias}", "alias": alias, "model_file": model_file.name,
                               "file_gb": round(size_gb, 3), "load_s": round(load_s, 2), "ctx": CTX, "threads": THREADS,
                               "before": before, "after": after, "listen": f"127.0.0.1:{PORT}",
                               "models_endpoint": models_json,
                               "build_info": props.get("build_info"), "total_slots": props.get("total_slots")})

        d = done("benchmark.jsonl")
        msgs = [{"role": "user", "content": PERF_PROMPT}]
        for n in range(1, 6):
            key = f"perf_{alias}_{n}"
            if key in d:
                continue
            smp = sysmon.Sampler(proc.pid)
            smp.start()
            res = client.chat(alias, msgs, **PERF_PARAMS)
            vals = smp.stop()
            res.update(key=key, alias=alias, run=n, first=(n == 1),
                       gen_mean=sysmon.mean_of(vals) if vals else None, gen_max=sysmon.max_of(vals) if vals else None,
                       n_samples=len(vals))
            append("benchmark.jsonl", res)
            print(key, res["latency_s"], res["completion_tokens"], res["tokens_per_s"], flush=True)

        d = done("queries.jsonl")
        for qid, kind, prompt in QUERIES:
            key = f"q_{alias}_{qid}"
            if key in d:
                continue
            res = client.chat(alias, [{"role": "user", "content": prompt}], **Q_PARAMS)
            res.update(key=key, alias=alias, qid=qid, kind=kind, prompt=prompt)
            append("queries.jsonl", res)
            print(key, res["latency_s"], res["completion_tokens"], flush=True)

        if alias == "qwen2.5-3b-instruct":
            d = done("temps.jsonl")
            for label, temp in TEMPS:
                for i in range(1, CREATIVE_N + 1):
                    key = f"temp_{alias}_{temp}_{i}"
                    if key in d:
                        continue
                    res = client.chat(alias, [{"role": "user", "content": CREATIVE}], temperature=temp,
                                      max_tokens=CREATIVE_MAX)
                    res.update(key=key, alias=alias, level=label, temperature=temp, rep=i)
                    append("temps.jsonl", res)
                    print(key, res["latency_s"], repr(res["text"][:60]), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main(sys.argv[1])
