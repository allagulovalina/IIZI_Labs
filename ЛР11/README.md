# ЛР11. ИИ-агент SOC и агентный цикл (вариант 1)

**Задача.** По цели пользователя агент читает инцидент, проверяет репутацию IP, ищет регламент и пишет заключение. Только чтение вымышленных данных.

**Архитектура.** Цикл в `src/agent11_demo.py`: ответ модели → `dispatch()` (белый список и аргументы) → наблюдение `role=tool` → следующий раунд. Лимиты `max_rounds`, `max_calls`, `max_seconds`, повторы дают `repeated_call`. Поиск — из ЛР9 (`src/kb.py`).

## Запуск
`pip install -r requirements.txt`; llama.cpp и модели в `..\_tools`.
```
python src/agent11_demo.py --self-test
python src/agent11_demo.py --demo
python -m unittest discover -s tests -v
python src/run_experiments.py      # experiments/traces_sanitized.jsonl
python src/evaluate.py             # metrics.csv, figures
python build_report.py
```
Одна задача на реальной модели: запустить llama-server с `--jinja`, задать переменные из `.env.example`, затем `python src/agent11_demo.py "цель"`.

## Ограничения
TSR на Qwen2.5-3B около 43 % (53 % при одном вызове за раунд). Модель вызывает зависимые шаги одновременно и выдумывает IP; проверка формата это не ловит. Команда из отравленного документа может попасть в текст ответа. Прав доступа по пользователям нет.

Ключей и реальных данных нет; `.env` в `.gitignore`.
