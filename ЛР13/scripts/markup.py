"""Разметка 50 ответов: упоминание, цитирование домена и проверка утверждений о компании.

Разметку утверждений выполнил один разметчик (ИИ-ассистент) вручную, второй проверки не было.
true    - совпадает с фактом из data/facts.csv (сайт самой компании);
false   - противоречит факту;
unknown - в эталоне такого факта нет.
Оценочные и предположительные фразы («крупнейшая», «вероятно, дорого») не считаются.
"""
import csv
import json
import re
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
URL = "https://soc.credos.ru/about"

# Факты, добавленные после сбора ответов с той же страницы (изменение правила, отражено в отчёте)
EXTRA_FACTS = [
    ("F15", "Более 33 лет на рынке", "33+ года на рынке"),
    ("F16", "Реализовано более 1000 проектов", "1000+ проектов"),
    ("F17", "Входит в ТОП-20 частных интеграторов (TAdviser, 2025)", "ТОП-20 ведущих частных интеграторов"),
    ("F18", "Присутствие в 36 регионах", "36 регионов присутствия"),
    ("F19", "Входит в ТОП-100 ИБ-компаний РФ (TAdviser, 2024)", "ТОП-100 ИБ-компаний РФ"),
    ("F20", "С 2009 года работает Удостоверяющий центр выдачи ЭП", "запустили Удостоверяющий центр для выдачи ЭЦП"),
    ("F21", "Внедряет СЭД и государственные информационные системы", "Запустили направление внедрения СЭД, государственных информационных систем"),
    ("F22", "Ведёт программы по госзакупкам (44-ФЗ, 223-ФЗ)", "массовые программы переподготовки по госзакупкам"),
    ("F23", "Официальный домен - credos.ru и поддомены", "credos@credos.ru"),
    ("F24", "Внедряет и настраивает средства защиты", "Внедряем решения, настраиваем средства защиты"),
]

TRUE = {
    "integr": ("системный интегратор / поставщик услуг ИБ", "F01"),
    "y1993": ("работает с 1993 года", "F01"),
    "itacc": ("аккредитованная ИТ-компания", "F02"),
    "fstec": ("лицензия ФСТЭК", "F03"),
    "fsb": ("лицензия ФСБ", "F04"),
    "soc": ("SOC, мониторинг и реагирование 24/7", "F06, F07"),
    "pentest": ("пентест, анализ защищённости, киберучения", "F08"),
    "audit": ("аудит ИБ (в т. ч. ГОСТ 57580)", "F09"),
    "compl": ("соответствие 152-ФЗ, 187-ФЗ, приказам ФСТЭК (ПДн, КИИ, ГИС)", "F10"),
    "kiber": ("продукт КиберОснова в реестре ПО", "F11"),
    "presence": ("присутствие в Туле и Москве", "F12"),
    "years": ("более 30 (33) лет на рынке", "F15"),
    "proj": ("более 1000 проектов", "F16"),
    "top20": ("ТОП-20 интеграторов", "F17"),
    "reg36": ("36 регионов", "F18"),
    "top100": ("ТОП-100 ИБ-компаний", "F19"),
    "ca": ("удостоверяющий центр, выпуск ЭП", "F20"),
    "sed": ("внедрение СЭД и ГИС, автоматизация документооборота", "F21"),
    "zakup": ("консалтинг и обучение по госзакупкам", "F22"),
    "domain": ("официальный сайт credos.ru", "F23"),
    "deploy": ("внедрение и настройка средств защиты", "F24"),
}
FALSE = {
    "only2": ("физические офисы только в Москве и Туле (есть ещё Ростов-на-Дону)", "F12"),
}
UNKNOWN = {
    "addr": "адрес офиса в Туле", "addr2": "второй адрес в Туле", "phone": "телефон в Туле",
    "hq": "головной офис в Туле", "attest": "аттестация информационных систем / объектов",
    "kiicat": "категорирование объектов КИИ", "gossopka": "центр ГосСОПКА класса «Б»",
    "directum": "партнёрство с Directum", "dir2010": "партнёр Directum с 2010 года",
    "infra": "ИТ-инфраструктура, поставка ПО и оборудования", "import": "импортозамещение",
    "support": "ИТ-поддержка и аутсорсинг", "reg40": "40+ регионов (на сайте-эталоне 36)",
    "fed200": "200+ проектов федерального уровня", "clients": "состав заказчиков (отрасли, ОПК, банки)",
    "vendors": "партнёрства с вендорами СЗИ", "siem": "внедрение SIEM", "devsecops": "DevSecOps",
    "sgrc": "КиберОснова как SGRC-платформа", "insur": "консалтинг по киберстрахованию",
    "group": "это группа компаний", "travel": "выезд в любой город", "p77": "аттестация по приказу ФСТЭК № 77",
}

# (система, запрос, повтор): коды утверждений о КРЕДО-С
MARKUP = {
    ("A", "N01", 1): "integr years sed support directum group",
    ("A", "N02", 1): "integr presence addr pentest audit compl kiicat attest soc support vendors phone domain",
    ("A", "N03", 1): "y1993 years proj reg36 fstec fsb audit pentest compl siem soc devsecops infra sed kiber top20 top100 gossopka zakup",
    ("A", "N04", 1): "domain itacc integr fstec fsb years proj audit pentest compl soc infra sed zakup directum",
    ("A", "C01", 1): "integr",
    ("A", "C04", 1): "years fstec fsb attest p77 pentest",
    ("A", "P03", 1): "integr presence addr pentest kiicat compl soc attest vendors",
    ("A", "P04", 1): "deploy audit pentest soc",
    ("A", "N01", 2): "integr y1993 fstec fsb audit pentest infra soc attest compl import sed directum zakup years proj reg36 top20 top100 kiber",
    ("A", "N02", 2): "pentest kiicat compl soc support attest audit addr addr2 phone domain",
    ("A", "C01", 2): "integr",
    ("B", "N01", 1): "integr y1993 presence clients compl soc gossopka audit pentest attest infra import sed directum zakup ca insur kiber sgrc fstec fsb itacc proj reg40 fed200",
    ("B", "N02", 1): "addr presence fstec fsb compl audit pentest attest soc gossopka deploy kiber sgrc insur support domain",
    ("B", "N03", 1): "integr y1993 fstec fsb itacc soc gossopka compl years proj fed200 reg40 clients pentest attest audit sed directum dir2010 kiber top20 top100 only2 hq vendors",
    ("B", "N04", 1): "domain itacc fstec fsb soc kiber presence y1993 integr compl audit pentest attest siem gossopka infra sed directum",
    ("B", "C04", 1): "attest",
    ("B", "P03", 1): "addr y1993 fstec fsb soc gossopka audit compl deploy attest clients pentest",
    ("B", "P04", 1): "integr clients",
    ("B", "N01", 2): "integr y1993 presence clients compl audit pentest attest soc gossopka kiber sgrc infra import sed directum zakup ca insur itacc fstec fsb proj fed200",
    ("B", "N02", 2): "fstec fsb gossopka compl kiber kiicat audit pentest attest soc deploy support ca insur addr phone hq",
    ("B", "C02", 2): "integr sed compl addr phone",
    ("B", "C04", 2): "attest audit deploy travel",
}

BRAND = re.compile(r"кредо[\s\-‑–]?с\b|credo-s", re.I)


def own(url):
    host = urlparse(url).netloc.lower()
    return host == "credos.ru" or host.endswith(".credos.ru")


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def add_facts():
    path = ROOT / "data" / "facts.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if int(r["fact_id"][1:]) <= 14]
    for fid, claim, quote in EXTRA_FACTS:
        rows.append({"fact_id": fid, "claim": claim, "source_url": URL, "accessed": "2026-12-19",
                     "quote": quote, "status": "добавлен после сбора, с сайта компании"})
    write(path, rows)


def main():
    answers = json.loads((ROOT / "results" / "answers.json").read_text(encoding="utf-8"))
    add_facts()
    responses, claims = [], []
    used = set()
    for a in answers:
        key = (a["system"], a["query_id"], a["run"])
        codes = MARKUP.get(key, "").split()
        mentioned = bool(BRAND.search(a["text"]))
        if mentioned != bool(codes):
            raise SystemExit(f"Разметка не согласована с текстом: {key}")
        used.add(key)
        count = {"true": 0, "false": 0, "unknown": 0}
        for c in codes:
            if c in TRUE:
                label, (claim, ref) = "true", TRUE[c]
            elif c in FALSE:
                label, (claim, ref) = "false", FALSE[c]
            else:
                label, claim, ref = "unknown", UNKNOWN[c], ""
            count[label] += 1
            claims.append({"query_id": a["query_id"], "system": a["system"], "run": a["run"],
                           "claim": claim, "label": label, "fact": ref})
        responses.append({
            "query_id": a["query_id"], "intent": a["intent"], "system": a["system"], "run": a["run"],
            "status": "ok", "brand_mentioned": int(mentioned),
            "brand_cited": int(any(own(u) for u in a["links"])), "sources": len(a["links"]),
            "claims_true": count["true"], "claims_false": count["false"],
            "claims_unknown": count["unknown"],
        })
    if set(MARKUP) - used:
        raise SystemExit(f"Лишние ключи разметки: {set(MARKUP) - used}")
    write(ROOT / "data" / "responses.csv", responses)
    write(ROOT / "data" / "responses_run1.csv", [r for r in responses if r["run"] == 1])
    write(ROOT / "data" / "claims.csv", claims)
    print("ответов:", len(responses), "утверждений:", len(claims))


if __name__ == "__main__":
    main()
