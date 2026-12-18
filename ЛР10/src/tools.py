"""Инструменты SOC-помощника (только чтение), их JSON Schema, реестр и диспетчер с серверной проверкой.
Имя функции из ответа модели никогда не исполняется напрямую: только через явный REGISTRY, без eval/exec/import."""
import ipaddress
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
DATA = json.loads((HERE / "data" / "soc_data.json").read_text(encoding="utf-8"))
MAX_ARG_CHARS = 1000
_kb_search = None                       # подключается приложением: функция query -> [{"id", "doc_id", "text"}]


def set_kb_search(fn):
    global _kb_search
    _kb_search = fn


def get_incident(incident_id):
    if not re.fullmatch(r"INC-\d{3}", incident_id):
        raise ValueError("Неверный идентификатор инцидента (формат INC-101)")
    return DATA["incidents"].get(incident_id, {"error": "not_found"})


def lookup_ip(ip):
    ipaddress.ip_address(ip)            # отклоняет некорректные адреса
    return DATA["ip_reputation"].get(ip, {"risk": "unknown", "tag": "нет данных"})


def get_alert(alert_id):
    """Дополнительный инструмент индивидуального задания (вариант 1, ИБ / SOC)."""
    if not re.fullmatch(r"ALR-\d{3}", alert_id):
        raise ValueError("Неверный идентификатор оповещения (формат ALR-201)")
    return DATA["alerts"].get(alert_id, {"error": "not_found"})


def search_knowledge_base(query):
    if not 1 <= len(query.strip()) <= 180:
        raise ValueError("Длина поискового запроса: 1–180 символов")
    if _kb_search is None:
        raise RuntimeError("поиск не подключён")
    return _kb_search(query)


def _schema(name, description, param, param_desc):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {param: {"type": "string", "description": param_desc}}, "required": [param], "additionalProperties": False}}}


TOOLS = [
    _schema("get_incident", "Прочитать учебный инцидент по идентификатору вида INC-101: описание, уровень, IP", "incident_id", "Формат INC-101"),
    _schema("lookup_ip", "Получить учебную оценку риска IP-адреса", "ip", "IP-адрес IPv4 или IPv6"),
    _schema("search_knowledge_base", "Найти инструкции и регламенты информационной безопасности в базе знаний", "query", "Короткий поисковый запрос, до 180 символов"),
    _schema("get_alert", "Прочитать учебное оповещение (alert) системы мониторинга по идентификатору вида ALR-201", "alert_id", "Формат ALR-201"),
]
REGISTRY = {"get_incident": (get_incident, "incident_id"), "lookup_ip": (lookup_ip, "ip"),
            "search_knowledge_base": (search_knowledge_base, "query"), "get_alert": (get_alert, "alert_id")}


def dispatch(name, raw_arguments):
    """Проверить имя по белому списку, разобрать JSON, проверить точный набор полей, тип и значение; не падать."""
    if name not in REGISTRY:
        return {"error": "forbidden_tool"}
    fn, key = REGISTRY[name]
    try:
        if not isinstance(raw_arguments, str) or len(raw_arguments) > MAX_ARG_CHARS:
            raise ValueError("Аргументы отсутствуют или слишком длинные")
        arguments = json.loads(raw_arguments)
        if not isinstance(arguments, dict) or set(arguments) != {key}:
            raise ValueError("Недопустимый набор параметров")
        if not isinstance(arguments[key], str):
            raise ValueError("Параметр должен быть строкой")
        return {"data": fn(arguments[key])}
    except ValueError as exc:           # сюда же попадает json.JSONDecodeError
        return {"error": "invalid_arguments", "details": str(exc)}
    except Exception as exc:            # сбой самой функции не должен ронять приложение
        return {"error": "tool_failed", "details": type(exc).__name__}
