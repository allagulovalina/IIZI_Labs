"""Проверяет, открываются ли ссылки из ответов, где упомянута компания."""
import csv
import json
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]


def check(url):
    safe = quote(url, safe=":/?&=%#+,;@~!$'()*-._")
    req = urllib.request.Request(safe, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return str(resp.status)
    except urllib.error.HTTPError as err:
        return str(err.code)
    except Exception as err:  # сеть, TLS, тайм-аут
        return type(getattr(err, "reason", err)).__name__


def main():
    answers = json.loads((ROOT / "results" / "answers.json").read_text(encoding="utf-8"))
    with (ROOT / "data" / "responses.csv").open(encoding="utf-8-sig", newline="") as f:
        brand = {(r["query_id"], r["system"], int(r["run"])) for r in csv.DictReader(f)
                 if r["brand_mentioned"] == "1"}
    urls = sorted({u for a in answers if (a["query_id"], a["system"], a["run"]) in brand
                   for u in a["links"] if u.startswith("http")})
    with ThreadPoolExecutor(6) as pool:
        codes = list(pool.map(check, urls))
    with (ROOT / "data" / "url_check.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["url", "result"])
        w.writerows(zip(urls, codes))
    own = [(u, c) for u, c in zip(urls, codes) if re.match(r"https?://([\w-]+\.)?credos\.ru", u)]
    print("всего", len(urls), "открылись", codes.count("200"))
    print("домен компании", len(own), "открылись", sum(c == "200" for _, c in own))
    for u, c in zip(urls, codes):
        if c != "200":
            print(c, u)


if __name__ == "__main__":
    main()
