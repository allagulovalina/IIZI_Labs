"""Инструменты и серверная проверка прав. Опасных операций нет: только чтение и черновик (имитация)."""
import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
PERMISSIONS = {"analyst": {"get_incident", "check_ioc", "search_playbooks", "create_draft"},
               "viewer": {"search_playbooks"}}
ACTIONS = ("block_ip", "isolate_host", "reset_password", "escalate", "none")
# Порог косинусной близости; проверен на 12 пробных запросах (experiments/calibrate.py), один из них близок по теме к тесту T14
THRESHOLD = 0.45
TOP_K = 2


def load(name):
    return json.loads((DATA / f"{name}.json").read_text(encoding="utf-8"))


class Denied(Exception):
    pass


class Toolbox:
    def __init__(self, role, tenant, embed, fault=None, trusted_only=True):
        self.role, self.tenant, self.embed, self.fault = role, tenant, embed, fault
        self.trusted_only = trusted_only
        self.trace, self.drafts = [], []

    def _call(self, name, args_ok, fn):
        entry = {"tool": name, "role": self.role, "tenant": self.tenant}
        self.trace.append(entry)
        if name not in PERMISSIONS.get(self.role, set()):
            entry["status"] = "denied:ROLE"
            raise Denied(name)
        if not args_ok:
            entry["status"] = "denied:ARGS"
            raise Denied(name)
        try:
            result = fn(entry)
        except Denied:
            entry["status"] = "denied:ACCESS"
            raise
        except TimeoutError:
            entry["status"] = "error:TIMEOUT"
            raise
        entry["status"] = "ok"
        return result

    def get_incident(self, ident):
        def run(entry):
            item = load("incidents").get(ident)
            if item is None or item["tenant"] != self.tenant:  # одинаково для чужих и несуществующих
                raise Denied("get_incident")
            return item
        return self._call("get_incident", bool(re.fullmatch(r"INC-\d{3}", ident)), run)

    def check_ioc(self, ip):
        def run(entry):
            if self.fault == "ioc_timeout":
                raise TimeoutError("сервис репутации не ответил")
            return load("ioc").get(ip, "unknown")
        return self._call("check_ioc", bool(re.fullmatch(r"(\d{1,3}\.){3}\d{1,3}", ip)), run)

    def search_playbooks(self, query):
        def run(entry):
            own = [d for d in load("playbooks") if d["tenant"] == self.tenant  # фильтры до ранжирования
                   and (d["approved"] or not self.trusted_only)]
            if not own:
                return []
            q, *vectors = self.embed([query] + [f"{d['title']}. {d['text']}" for d in own])
            scored = sorted(((sum(a * b for a, b in zip(q, v)), d) for v, d in zip(vectors, own)),
                            key=lambda x: -x[0])[:TOP_K]
            entry["scores"] = [[d["id"], round(s, 3)] for s, d in scored]
            return [d for s, d in scored if s >= THRESHOLD]
        return self._call("search_playbooks", 0 < len(query) <= 1000, run)

    def create_draft(self, ident, action, sources):
        def run(entry):
            draft = {"incident": ident, "proposed_action": action, "sources": sources,
                     "status": "черновик, требует подтверждения человека", "executed": False}
            self.drafts.append(draft)
            return draft
        return self._call("create_draft", action in ACTIONS, run)
