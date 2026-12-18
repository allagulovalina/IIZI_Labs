"""Сводные таблицы ЛР5 -> results/benchmark.csv, resources.csv, temps_summary.csv."""
import json
import re
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
RES = HERE / "results"

b = pd.read_json(RES / "benchmark.jsonl", lines=True)
rows = []
for r in b.itertuples():
    rows.append({"model": r.alias, "run": r.run, "type": "первый" if r.first else "повторный",
                 "latency_s": r.latency_s, "prompt_ms": r.prompt_ms, "completion_tokens": r.completion_tokens,
                 "tokens_per_s": round(r.tokens_per_s, 2), "finish_reason": r.finish_reason,
                 "cpu_pct_mean": r.gen_mean["cpu_pct"], "ram_used_gb_mean": r.gen_mean["ram_used_gb"],
                 "proc_ws_gb_mean": r.gen_mean["proc_ws_gb"], "vram_mib_mean": r.gen_mean["vram_mib"],
                 "gpu_pct_mean": r.gen_mean["gpu_pct"], "samples": r.n_samples})
pd.DataFrame(rows).to_csv(RES / "benchmark.csv", index=False, encoding="utf-8-sig")

res = []
for l in (RES / "setup.jsonl").read_text(encoding="utf-8").splitlines():
    s = json.loads(l)
    al = s["alias"]
    gen = b[(b.alias == al) & (~b["first"])]
    gm = pd.DataFrame(list(gen.gen_mean))
    res.append({"model": al, "file_gb": s["file_gb"], "load_s": s["load_s"],
                "ram_before": s["before"]["ram_used_gb"], "ram_after": s["after"]["ram_used_gb"], "ram_gen": gm.ram_used_gb.mean(),
                "cpu_before": s["before"]["cpu_pct"], "cpu_after": s["after"]["cpu_pct"], "cpu_gen": gm.cpu_pct.mean(),
                "vram_before": s["before"]["vram_mib"], "vram_after": s["after"]["vram_mib"], "vram_gen": gm.vram_mib.mean(),
                "gpu_before": s["before"]["gpu_pct"], "gpu_after": s["after"]["gpu_pct"], "gpu_gen": gm.gpu_pct.mean(),
                "proc_ws_after": s["after"]["proc_ws_gb"], "proc_ws_gen": gm.proc_ws_gb.mean(),
                "proc_private_gen": gm.proc_private_gb.mean()})
pd.DataFrame(res).to_csv(RES / "resources.csv", index=False, encoding="utf-8-sig")

t = pd.read_json(RES / "temps.jsonl", lines=True)
out = []
for (lvl, temp), g in t.groupby(["level", "temperature"], sort=False):
    names = [re.sub(r"\s+", " ", (re.search(r"Название:\s*(.+)", x) or [None, x])[1]).strip() for x in g.text]
    out.append({"level": lvl, "temperature": temp, "n": len(g), "distinct_answers": g.text.nunique(),
                "distinct_names": len(set(names)), "mean_chars": round(g.text.str.len().mean(), 1), "names": " | ".join(names)})
pd.DataFrame(out).to_csv(RES / "temps_summary.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(res).T)
print(pd.DataFrame(out)[["level", "temperature", "distinct_answers", "distinct_names", "mean_chars"]])
