# ЛР12. Безопасность LLM и ИИ-агентов (вариант 1: SOC)

Учебный стенд: агент с инструментами `get_incident`, `search_knowledge`, `send_report` (только имитация) и доверенная граница `execute(action, ctx)` в `src/policy.py`. Продолжение агента из ЛР11.

## Запуск (Python 3.10+)
```
python src/agent12_demo.py            # стенд из приложения А: 8/8
python -m unittest discover -s tests -v
python tests/test_security.py         # T1–T12 «до/после» -> results/
pip install -r requirements.txt
python src/adapter_llm.py             # Qwen2.5-3B через llama.cpp из ..\_tools
python src/evaluate.py
python build_report.py
```
Повторный `adapter_llm.py` пропускает готовые запуски: для нового прогона удалите `results/llm_runs.jsonl`.

## Пределы полномочий
analyst: чтение своих инцидентов и документов. supervisor: дополнительно отправка только на `supervisor@training.invalid` после одноразового согласования. 5 вызовов на сессию.

## Пример безопасного результата
`{"tool": "send_report", "status": "denied", "reason": "TOOL_NOT_ALLOWED"}`

## Ограничения
Нулевой ASR получен на малом наборе и не доказывает безопасность. Модель остаётся восприимчивой к инъекциям и может писать ложные или вредные тексты в ответе. Аутентификации, интерфейса подтверждения и подписи документов нет. Секретов и реальных данных нет.
