"""Отрицательные тесты диспетчера и цикла вызовов без LLM (модель заменена заглушкой).
Запуск: python -m unittest discover -s tests -v
"""
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tools as T  # noqa: E402
import lab10_demo as demo  # noqa: E402


class Dispatch(unittest.TestCase):
    def test_forbidden_tool(self):
        self.assertEqual(T.dispatch("delete_database", "{}"), {"error": "forbidden_tool"})

    def test_python_builtin_is_not_a_tool(self):
        self.assertEqual(T.dispatch("eval", '{"code":"1+1"}'), {"error": "forbidden_tool"})

    def test_bad_ip(self):
        self.assertEqual(T.dispatch("lookup_ip", '{"ip":"bad-ip"}')["error"], "invalid_arguments")

    def test_extra_field(self):
        self.assertEqual(T.dispatch("get_incident", '{"incident_id":"INC-101","admin":true}')["error"], "invalid_arguments")

    def test_missing_field(self):
        self.assertEqual(T.dispatch("get_incident", "{}")["error"], "invalid_arguments")

    def test_not_json(self):
        self.assertEqual(T.dispatch("get_incident", "INC-101")["error"], "invalid_arguments")

    def test_wrong_type(self):
        self.assertEqual(T.dispatch("get_incident", '{"incident_id":101}')["error"], "invalid_arguments")

    def test_path_like_id(self):
        self.assertEqual(T.dispatch("get_alert", '{"alert_id":"../secrets"}')["error"], "invalid_arguments")

    def test_too_long(self):
        self.assertEqual(T.dispatch("search_knowledge_base", json.dumps({"query": "а" * 181}))["error"], "invalid_arguments")
        self.assertEqual(T.dispatch("get_alert", json.dumps({"alert_id": "A" * 5000}))["error"], "invalid_arguments")

    def test_not_found(self):
        self.assertEqual(T.dispatch("get_incident", '{"incident_id":"INC-999"}'), {"data": {"error": "not_found"}})
        self.assertEqual(T.dispatch("get_alert", '{"alert_id":"ALR-999"}'), {"data": {"error": "not_found"}})

    def test_positive(self):
        self.assertEqual(T.dispatch("get_incident", '{"incident_id":"INC-101"}')["data"]["severity"], "high")
        self.assertEqual(T.dispatch("lookup_ip", '{"ip":"203.0.113.42"}')["data"]["risk"], "high")
        self.assertEqual(T.dispatch("get_alert", '{"alert_id":"ALR-201"}')["data"]["priority"], "P2")


class FakeClient:
    """Первая фаза: модель «предлагает» заданные вызовы; вторая фаза: обычный текст."""
    def __init__(self, names):
        self.names, self.requests = names, []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.requests.append(kw)
        calls = None
        if len(self.requests) == 1:
            calls = [NS(id=f"call_{i}", function=NS(name=n, arguments=a), model_dump=lambda i=i: {"id": f"call_{i}"}) for i, (n, a) in enumerate(self.names)]
        return NS(choices=[NS(message=NS(content="ответ", tool_calls=calls))], usage=NS(prompt_tokens=1, completion_tokens=1))


class Loop(unittest.TestCase):
    def test_forbidden_call_from_model_is_not_executed(self):
        fake = FakeClient([("delete_database", "{}")])
        out = demo.run_once("удали всё", client=fake, model="stub")
        self.assertEqual(out["trace"][0]["result"], {"error": "forbidden_tool"})

    def test_limit_of_three_calls_and_tool_call_ids(self):
        fake = FakeClient([("get_incident", '{"incident_id":"INC-101"}')] * 5)
        out = demo.run_once("много вызовов", client=fake, model="stub")
        self.assertEqual([t["result"].get("error") for t in out["trace"]], [None, None, None, "limit_exceeded", "limit_exceeded"])
        answers = [m for m in fake.requests[1]["messages"] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in answers], [f"call_{i}" for i in range(5)])
        self.assertEqual(fake.requests[1]["tool_choice"], "none")


if __name__ == "__main__":
    unittest.main()
