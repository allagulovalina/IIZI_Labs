"""Переносит ответы ИИ-поиска из журнала сессии сбора в results/answers.json и evidence/*.txt.

Использование: python extract_answers.py <журнал.jsonl>
Ответы взяты дословно из результатов чтения страницы (маркер geo13).
"""
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYSTEMS = {"A": "Bing (режим ИИ)", "B": "Google (режим ИИ)"}
OMSK = timezone(timedelta(hours=6))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def resolve(url):
    """Возвращает адрес, на который ведёт ссылка google.com/goto."""
    if "google.com/goto" not in url:
        return url
    opener = urllib.request.build_opener(NoRedirect)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for _ in range(3):
        try:
            opener.open(req, timeout=20)
        except urllib.error.HTTPError as err:
            if err.headers.get("Location"):
                return err.headers["Location"]
        except OSError:
            pass
        time.sleep(2)
    return "не раскрыта"


def tool_texts(path):
    for line in path.open(encoding="utf-8"):
        content = (json.loads(line).get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") != "tool_result":
                continue
            inner = block.get("content")
            if isinstance(inner, str):
                yield inner
            elif isinstance(inner, list):
                for part in inner:
                    if part.get("type") == "text":
                        yield part["text"]


def records(path):
    decoder = json.JSONDecoder()
    seen = set()
    for text in tool_texts(path):
        pos = 0
        while (start := text.find("{", pos)) != -1:
            try:
                obj, end = decoder.raw_decode(text, start)
            except ValueError:
                pos = start + 1
                continue
            pos = end
            if isinstance(obj, dict) and obj.get("geo13") in SYSTEMS:
                key = (obj["geo13"], obj["q"], obj["time"])
                if key not in seen:
                    seen.add(key)
                    yield obj


def main():
    with (ROOT / "data" / "queries.csv").open(encoding="utf-8-sig", newline="") as f:
        queries = list(csv.DictReader(f))
    text_col = next(c for c in queries[0] if c in ("text", "query", "query_text", "question"))
    by_text = {q[text_col]: q for q in queries}

    runs, out = {}, []
    for rec in sorted(records(Path(sys.argv[1])), key=lambda r: r["time"]):
        q = by_text.get(rec["q"])
        if q is None:
            print("пропущен неизвестный запрос:", rec["q"])
            continue
        key = (rec["geo13"], q["query_id"])
        runs[key] = runs.get(key, 0) + 1
        body = rec["text"]
        cut = body.find(body[:40], 200)
        if rec["geo13"] == "A" and cut > 0:
            body = body[:cut]
        when = datetime.fromisoformat(rec["time"].replace("Z", "+00:00")).astimezone(OMSK)
        links = []
        for link in rec["links"]:
            link = resolve(link)
            if "support.microsoft" not in link and link not in links:
                links.append(link)
        out.append({
            "query_id": q["query_id"], "intent": q["intent"], "system": rec["geo13"],
            "system_name": SYSTEMS[rec["geo13"]], "run": runs[key], "query": rec["q"],
            "time": when.strftime("%H:%M:%S"), "checked_at": when.isoformat(timespec="seconds"), "links": links, "text": body.strip(),
        })

    out.sort(key=lambda r: (r["system"], r["run"], r["query_id"]))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "evidence").mkdir(exist_ok=True)
    (ROOT / "results" / "answers.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in out:
        head = (f"Запрос {r['query_id']}: {r['query']}\nСистема: {r['system_name']}; "
                f"повтор {r['run']}; время (Омск): {r['time']}\nИсточники:\n"
                + "\n".join(f"  {u}" for u in r["links"] or ["не показаны"]))
        (ROOT / "raw" / f"{r['query_id']}_{r['system']}_{r['run']}.txt").write_text(
            f"{head}\n\n{r['text']}\n", encoding="utf-8")
    for s in SYSTEMS:
        for n in (1, 2):
            print(s, "повтор", n, ":", sum(1 for r in out if r["system"] == s and r["run"] == n))


if __name__ == "__main__":
    main()
