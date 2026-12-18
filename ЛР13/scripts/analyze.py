"""Дополнительные показатели, протокол сбора, выборка на перепроверку и диаграммы."""
import csv
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"A": "A — Bing", "B": "B — Google"}
COLORS = {"A": "#257de0", "B": "#f47230"}


def read(name):
    with (ROOT / "data" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT / "data" / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def own(host):
    return host == "credos.ru" or host.endswith(".credos.ru")


def rate(rows, field):
    n = sum(int(r[field]) for r in rows)
    return {"n": n, "of": len(rows), "pct": round(100 * n / len(rows), 1)}


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "charts" / name, dpi=180)
    plt.close(fig)


def main():
    (ROOT / "results" / "charts").mkdir(parents=True, exist_ok=True)
    answers = json.loads((ROOT / "results" / "answers.json").read_text(encoding="utf-8"))
    rows, claims = read("responses.csv"), read("claims.csv")
    write("protocol.csv", [{
        "query_id": a["query_id"], "intent": a["intent"], "system": a["system"], "run": a["run"],
        "status": "ok", "checked_at": a["checked_at"], "search_mode": "web, режим ИИ", "region": "RU",
        "model_version": "не указана",
        "answer_file": f"evidence/{a['query_id']}_{a['system']}_{a['run']}.txt",
        "source_urls": " ".join(a["links"]),
    } for a in answers])

    metrics = {}
    run1 = [r for r in rows if r["run"] == "1"]
    for s in "AB":
        block = [r for r in run1 if r["system"] == s]
        groups = {"brand": [r for r in block if r["intent"] == "брендовый"],
                  "other": [r for r in block if r["intent"] != "брендовый"]}
        m = {g: {"mention": rate(b, "brand_mentioned"), "citation": rate(b, "brand_cited")}
             for g, b in groups.items()}
        c = Counter(x["label"] for x in claims if x["system"] == s and x["run"] == "1")
        m["claims"] = {k: c[k] for k in ("true", "unknown", "false")}
        hosts = Counter()
        for a in answers:
            if a["system"] == s and a["run"] == 1:
                hosts.update(urlparse(u).netloc.removeprefix("www.") for u in a["links"] if u.startswith("http"))
        m["sources"] = {"total": sum(hosts.values()), "own": sum(v for h, v in hosts.items() if own(h)),
                        "top": hosts.most_common(8)}
        m["no_sources"] = sum(1 for a in answers if a["system"] == s and a["run"] == 1 and not a["links"])
        metrics[s] = m

    index = {(r["query_id"], r["system"], r["run"]): r for r in rows}
    pairs = []
    for r in rows:
        if r["run"] == "2":
            first = index[(r["query_id"], r["system"], "1")]
            pairs.append({"query_id": r["query_id"], "system": r["system"],
                          "mention_1": first["brand_mentioned"], "mention_2": r["brand_mentioned"],
                          "cited_1": first["brand_cited"], "cited_2": r["brand_cited"]})
    metrics["repeats"] = sorted(pairs, key=lambda p: (p["system"], p["query_id"]))
    (ROOT / "results" / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")

    sample = {("N02", "A", "1"), ("N03", "B", "1"), ("C04", "A", "1"), ("P03", "B", "1"), ("N01", "A", "1")}
    write("second_check.csv", [dict(x, second_label="", comment="") for x in claims
                               if (x["query_id"], x["system"], x["run"]) in sample])

    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    for ax, key, title in zip(axes, ("mention", "citation"),
                              ("Упоминание компании", "Ссылка на домен компании")):
        for i, s in enumerate("AB"):
            vals = [metrics[s][g][key] for g in ("brand", "other")]
            xs = [j + (i - .5) * .36 for j in range(2)]
            ax.bar(xs, [v["pct"] for v in vals], .34, color=COLORS[s], label=NAMES[s])
            for x, v in zip(xs, vals):
                ax.text(x, v["pct"] + 2, f"{v['n']}/{v['of']}", ha="center", fontsize=9)
        ax.set_xticks([0, 1], ["брендовые (4)", "небрендовые (16)"])
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 112)
        ax.grid(axis="y", color="#e5e5e0")
        style(ax)
    axes[0].set_ylabel("% ответов")
    axes[1].legend(frameon=False)
    save(fig, "mention_citation.png")

    fig, ax = plt.subplots(figsize=(8, 2.6))
    parts = [("true", "верно", "#257de0"), ("unknown", "не подтверждено", "#b9b9b2"),
             ("false", "ложно", "#c62f2f")]
    left = {"A": 0, "B": 0}
    for key, label, color in parts:
        for y, s in enumerate("AB"):
            v = metrics[s]["claims"][key]
            ax.barh(y, v, .6, left=left[s], color=color, edgecolor="white", linewidth=1.5,
                    label=label if y == 0 else None)
            if v > 4:
                ax.text(left[s] + v / 2, y, str(v), ha="center", va="center",
                        color="black" if key == "unknown" else "white")
            elif key == "false":
                ax.text(left[s] + v + 1, y, f"ложно: {v}", va="center")
            left[s] += v
    ax.set_yticks([0, 1], [NAMES["A"], NAMES["B"]])
    ax.invert_yaxis()
    ax.set_xlim(0, max(left.values()) * 1.12)
    ax.set_xlabel("число утверждений о компании (20 основных ответов каждой системы)")
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.22))
    style(ax)
    ax.spines["bottom"].set_visible(False)
    save(fig, "claims.png")

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, s in zip(axes, "AB"):
        top = metrics[s]["sources"]["top"]
        ax.barh(range(len(top)), [v for _, v in top],
                color=["#257de0" if own(h) else "#b9b9b2" for h, _ in top])
        ax.set_yticks(range(len(top)), [h for h, _ in top], fontsize=8)
        for y, (_, v) in enumerate(top):
            ax.text(v + .2, y, str(v), va="center", fontsize=8)
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_title(f"{NAMES[s]}: всего ссылок {metrics[s]['sources']['total']}", fontsize=10)
        style(ax)
        ax.spines["bottom"].set_visible(False)
    fig.text(.5, .005, "синим выделены домены компании", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(ROOT / "results" / "charts" / "sources.png", dpi=180)
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
