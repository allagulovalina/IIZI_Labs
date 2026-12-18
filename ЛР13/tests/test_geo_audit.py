"""Обязательные тесты п. 6.3 на УЧЕБНЫХ (вымышленных) данных из методических указаний."""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "scripts"))
import geo_audit as G  # noqa: E402

SAMPLE = """query_id,intent,system,run,status,brand_mentioned,brand_cited,claims_true,claims_false,claims_unknown
N01,брендовый,Поиск_A,1,ok,1,1,2,0,0
N02,брендовый,Поиск_A,1,ok,1,0,1,1,0
I01,информационный,Поиск_A,1,ok,0,0,1,0,1
N01,брендовый,Поиск_B,1,ok,1,1,2,0,0
N02,брендовый,Поиск_B,1,ok,0,0,1,0,1
I01,информационный,Поиск_B,1,unavailable,,,,,
"""


def rows(text):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "r.csv"
        p.write_text(text, encoding="utf-8")
        return G.read_rows(p)


def total(result, system, intent="ИТОГО"):
    return next(r for r in result if r["system"] == system and r["intent"] == intent)


class Audit(unittest.TestCase):
    def test_1_sample_has_two_totals(self):
        res = G.calculate(rows(SAMPLE))
        self.assertEqual(sum(r["intent"] == "ИТОГО" for r in res), 2)
        self.assertEqual(total(res, "Поиск_A")["mention_%"], 66.7)

    def test_2_missing_column(self):
        with self.assertRaisesRegex(ValueError, "query_id"):
            rows(SAMPLE.replace("query_id,", "qid,", 1))

    def test_3_duplicate(self):
        with self.assertRaisesRegex(ValueError, "Повтор"):
            G.calculate(rows(SAMPLE + "N01,брендовый,Поиск_A,1,ok,1,1,2,0,0\n"))

    def test_4_unavailable_is_attempt_only(self):
        t = total(G.calculate(rows(SAMPLE)), "Поиск_B")
        self.assertEqual((t["attempts"], t["answered"], t["completion_%"]), (3, 2, 66.7))

    def test_5_no_answers_gives_nd(self):
        t = total(G.calculate(rows(SAMPLE)), "Поиск_B", "информационный")
        self.assertEqual((t["mention_%"], t["false_claim_%"]), ("н/д", "н/д"))


if __name__ == "__main__":
    unittest.main()
