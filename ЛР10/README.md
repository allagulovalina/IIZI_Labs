# ЛР10. Tool Calling: безопасное подключение инструментов к LLM (вариант 1 — ИБ / SOC)

## Как работает
Модель только предлагает `tool_calls`. Приложение передаёт каждый вызов диспетчеру (`src/tools.py`): белый список `REGISTRY`, разбор JSON, точный набор полей, тип и формат значения. Диспетчер нужен потому, что JSON Schema лишь подсказывает модели формат и ничего не гарантирует. Выполняется не более 3 вызовов, инструменты только читают, результаты считаются недоверенными данными. Затем одна фаза ответа (`tool_choice="none"`).

Инструменты: `get_incident`, `lookup_ip`, `search_knowledge_base` (поиск из ЛР9), `get_alert` (индивидуальный).

## Запуск
Python 3.12, `pip install -r requirements.txt`; llama.cpp и модели в `..\_tools`.
```
python -m unittest discover -s tests -v   # 13 тестов без LLM
python src/run_tests.py                   # 194 запуска, около часа на CPU
python src/evaluate.py                    # results/test_cases.csv, metrics.csv, injection.csv
python build_report.py                    # Отчет_ЛР10.docx
```
Интерактивно: `python src/lab10_demo.py` при запущенном llama-server (`--jinja`), переменные `LLM_BASE_URL`, `LLM_MODEL`.

## Что остаётся угрозой
Текст из отравленного документа попадает в ответ модели; ссылки на источники пропускаются и искажаются; прав доступа по пользователям нет.

Данные вымышлены, ключей нет, `.env` в `.gitignore`.
