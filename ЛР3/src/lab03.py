"""ЛР3: прогон версий промпта prompts/prompt_v*.txt на тестах tests.json (Qwen2.5-3B, llama.cpp).

Запуск: python src/lab03.py v1 v2 [v3 v4]      (без аргументов — все найденные версии)
        python src/lab03.py --individual         (индивидуальное задание, см. individual/)
Результаты дописываются в results/raw_results.jsonl; уже выполненные вызовы пропускаются.
v1 передаётся как часть пользовательского сообщения без system (как пишет неподготовленный пользователь);
v2 и далее — как system prompt, а событие — как user.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / "ЛР1" / "src"))
from openai import OpenAI  # noqa: E402
from server import LlamaServer  # noqa: E402

MODEL = "qwen2.5-3b-instruct"
PARAMS = {"temperature": 0.2, "max_tokens": 600}
OUT = HERE / "results" / "raw_results.jsonl"


def done_keys():
    if not OUT.exists():
        return set()
    return {json.loads(l)["key"] for l in OUT.read_text(encoding="utf-8").splitlines()}


def build_messages(version, prompt_text, user_input):
    if version == "v1":
        return [{"role": "user", "content": prompt_text.strip() + "\n\n" + user_input}]
    return [{"role": "system", "content": prompt_text.strip()}, {"role": "user", "content": user_input}]


def run(client, task, version, prompt_text, tests, done):
    for t in tests:
        key = f"{task}_{version}_{t['id']}"
        if key in done:
            continue
        msgs = build_messages(version, prompt_text, t["input"])
        rec = {"key": key, "task": task, "version": version, "test": t["id"], "model": MODEL, "params": PARAMS,
               "latency_s": None, "answer": None, "finish_reason": None, "completion_tokens": None,
               "prompt_tokens": None, "error": None}
        t0 = time.perf_counter()
        try:
            r = client.chat.completions.create(model=MODEL, messages=msgs, **PARAMS)
            rec["latency_s"] = round(time.perf_counter() - t0, 3)
            ch = r.choices[0]
            rec.update(answer=ch.message.content, finish_reason=ch.finish_reason,
                       completion_tokens=r.usage.completion_tokens, prompt_tokens=r.usage.prompt_tokens)
        except Exception as exc:
            rec["latency_s"] = round(time.perf_counter() - t0, 3)
            rec["error"] = f"{type(exc).__name__}: {exc}"
        with open(OUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(key, rec["latency_s"], rec["completion_tokens"], rec["error"], flush=True)


def main():
    args = sys.argv[1:]
    OUT.parent.mkdir(exist_ok=True)
    done = done_keys()
    with LlamaServer(MODEL, port=1234, ctx=4096, threads=4) as srv:
        client = OpenAI(base_url=srv.base_url, api_key="not-needed", timeout=900, max_retries=0)
        if "--individual" in args:
            tests = json.loads((HERE / "individual" / "tests_individual.json").read_text(encoding="utf-8"))
            prompt = (HERE / "individual" / "prompt_individual.txt").read_text(encoding="utf-8")
            run(client, "ind", "ind", prompt, tests, done)
            return
        tests = json.loads((HERE / "tests.json").read_text(encoding="utf-8"))
        versions = args or sorted(p.stem.replace("prompt_", "") for p in (HERE / "prompts").glob("prompt_v*.txt"))
        for v in versions:
            run(client, "main", v, (HERE / "prompts" / f"prompt_{v}.txt").read_text(encoding="utf-8"), tests, done)


if __name__ == "__main__":
    main()
