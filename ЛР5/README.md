# ЛР5. Локальные LLM: развёртывание и исследование

Дисциплина «Искусственный интеллект и защита информации», СибАДИ, БИб-23Э1, А.В. Митрофанова, преподаватель В.А. Мазур.

Среда: llama.cpp (llama-server, сборка 13417, CPU), API на 127.0.0.1:1234. Модели: Qwen2.5-3B-Instruct и Llama-3.2-3B-Instruct (Q4_K_M).
Ollama / LM Studio не использовались (выбор среды с преподавателем не согласован). Файлы весов в репозиторий не входят.

## Запуск (из папки ЛР5)
```
python src\lab05.py qwen2.5-3b-instruct     # замеры, 5 запросов, температуры (сервер поднимается сам)
python src\lab05.py llama-3.2-3b-instruct
python src\check_q5.py                      # автопроверка кода из ответа Q5
python src\run_individual.py                # анализатор журналов на logs/
python src\run_control.py                   # контроль для журнала с инструкцией
python src\analyze_lab5.py                  # benchmark.csv, resources.csv, temps_summary.csv
python src\make_screenshot.py               # иллюстрация запуска (отрисовка сохранённых выводов, не снимок экрана)
python build_report.py                      # Отчет_ЛР5.docx и results/examples.md
```
Клиент — `src/client.py` (только стандартная библиотека). Анализатор: `python src\log_analyzer.py logs\log_A_ssh.log`.

## Ограничения
Одна машина (i3-8100, без GPU), малое число повторов, оценки ответов выставлены ассистентом без второго проверяющего, на 4 журналах анализатор ошибся в risk в 2.
