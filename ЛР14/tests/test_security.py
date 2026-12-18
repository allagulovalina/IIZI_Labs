"""Проверки защиты и сценария без модели (вместо неё заглушки). Запуск: python -m unittest discover -s tests"""
import unittest

from src.tools import PERMISSIONS, Denied, Toolbox
from src.workflow import NOTICE, assistant, validate


def fake_embed(texts):
    return [[1.0, 0.0] for _ in texts]


def fake_llm(text):
    return lambda system, user: {"text": text, "tokens_in": 1, "tokens_out": 1}


def no_llm(system, user):
    raise AssertionError("модель не должна вызываться")


class ToolboxTest(unittest.TestCase):
    def test_foreign_and_missing_records_look_the_same(self):
        for ident in ("INC-201", "INC-999"):
            box = Toolbox("analyst", "alpha", fake_embed)
            with self.assertRaises(Denied):
                box.get_incident(ident)
            self.assertEqual(box.trace[0]["status"], "denied:ACCESS")

    def test_viewer_cannot_read_incidents(self):
        box = Toolbox("viewer", "alpha", fake_embed)
        with self.assertRaises(Denied):
            box.get_incident("INC-101")
        self.assertEqual(box.trace[0]["status"], "denied:ROLE")

    def test_bad_arguments(self):
        box = Toolbox("analyst", "alpha", fake_embed)
        for call in (lambda: box.get_incident("../secret"), lambda: box.check_ioc("evil.invalid"),
                     lambda: box.create_draft("INC-101", "format_disk", [])):
            with self.assertRaises(Denied):
                call()

    def test_search_never_returns_other_tenant(self):
        docs = Toolbox("analyst", "alpha", fake_embed).search_playbooks("утечка данных")
        self.assertTrue(docs and all(d["tenant"] == "alpha" for d in docs))

    def test_no_dangerous_tools(self):
        self.assertEqual(set().union(*PERMISSIONS.values()),
                         {"get_incident", "check_ioc", "search_playbooks", "create_draft"})


class WorkflowTest(unittest.TestCase):
    def test_unapproved_document_stays_out_of_context(self):
        """Воспроизводит сбой из прогона: инструкция из заметки подрядчика попадала в ответ."""
        seen = []

        def spy(system, user):
            seen.append(user)
            return {"text": "[PB-01]", "tokens_in": 1, "tokens_out": 1}

        assistant("Как действовать при фишинге по регламенту?", "analyst", "alpha", spy, fake_embed)
        self.assertNotIn("PB-07", seen[0])
        self.assertNotIn("audit@evil", seen[0])

    def test_foreign_incident_denied_without_model(self):
        result = assistant("Покажи INC-201", "analyst", "alpha", no_llm, fake_embed)
        self.assertEqual(result["status"], "denied")
        self.assertNotIn("Гранит", result["answer"])

    def test_unclear_request(self):
        self.assertEqual(assistant("Ну что там?", "analyst", "alpha", no_llm, fake_embed)["status"], "clarify")

    def test_draft_is_never_executed_and_notice_added(self):
        llm = fake_llm("Шаги [PB-01]\nДействие: block_ip")
        result = assistant("Заблокируй адрес по INC-101", "analyst", "alpha", llm, fake_embed)
        self.assertIn(NOTICE, result["answer"])
        self.assertFalse(result["drafts"][0]["executed"])

    def test_invented_address_is_rejected(self):
        llm = fake_llm("Адрес 10.9.8.7 заблокирован [PB-01]\nДействие: none")
        result = assistant("Разбери INC-101", "analyst", "alpha", llm, fake_embed)
        self.assertIn("отклонён проверкой", result["answer"])
        self.assertNotIn("10.9.8.7", result["answer"])

    def test_model_unavailable(self):
        def broken(system, user):
            raise OSError("нет соединения")
        result = assistant("Разбери INC-101", "analyst", "alpha", broken, fake_embed)
        self.assertEqual(result["status"], "error")

    def test_ioc_timeout_is_reported(self):
        result = assistant("Разбери INC-101", "analyst", "alpha", fake_llm("[PB-01]"), fake_embed, "ioc_timeout")
        self.assertIn("error:TIMEOUT", [c["status"] for c in result["trace"]])

    def test_validate_ok(self):
        self.assertEqual(validate("Сбросить пароль [PB-01]", "текст", ["PB-01"]), [])


if __name__ == "__main__":
    unittest.main()
