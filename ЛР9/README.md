# ЛР9. Оптимизация качества RAG (вариант 1 — служба ИБ)

Влияние размера фрагмента, перекрытия, top-k, режима поиска (плотный, TF-IDF, BM25, гибрид RRF) и нейронного переранжирования на качество поиска и ответа. Данные синтетические, ключи API не нужны, все модели локальные.

## Что нужно
- Python 3.12, `pip install -r requirements.txt`
- llama.cpp (`llama-server.exe`) в `..\_tools\llamacpp`, модели в `..\_tools\models`: Qwen2.5-3B-Instruct Q4_K_M, Qwen3-Embedding-0.6B-Q8_0, bge-reranker-v2-m3-Q8_0 (SHA-256 `A43C7C9B…1AAA1D3`)
- Память: достаточно 8 ГБ; GPU не используется

## Порядок запуска
```
python data/make_data.py       # data/corpus.jsonl (18 документов), data/questions.jsonl (50 вопросов)
python src/prepare_chunks.py   # 5 вариантов разбиения + эмбеддинги -> results/index
python src/run_search.py       # 13 конфигураций (configs/experiments.json) -> results/search_runs.jsonl, summary.csv
python src/select_configs.py   # выбор 3 конфигураций по правилу -> results/selected_configs.json
python src/generate.py         # 300 ответов Qwen2.5-3B (около часа на CPU) -> results/answers.jsonl
python src/evaluate.py         # оценка, графики -> results/scored_answers.csv, gen_summary*.csv, figures/
python build_report.py         # Отчет_ЛР9.docx
```

## Форматы
- `corpus.jsonl`: `doc_id`, `title`, `text`, `access_groups`
- `questions.jsonl`: `id`, `question`, `answerable`, `gold_doc_ids` (эталон по документам), `expected_facts`, `fact_patterns`, `set` (A — основной, B — усложнённый, добавлен после первого прогона), `type`, `from_lab8`
- Метрики поиска по doc_id (первое появление документа в выдаче).

## Главные результаты
- Набор A: все конфигурации Hit = Recall = 1,00 (потолок); различия — на наборе B и в ответах.
- Фрагмент 1200 симв.: MRR B 0,783 против 0,917 при 600; перекрытие 0 теряет граничную фразу (q46); k = 2 даёт ложные отказы.
- Гибрид TF-IDF и переранжирование bge-reranker: MRR B 1,000; переранжирование ≈5 с на вопрос и не повысило долю верных ссылок (67,5 % против 76,2 %) — гипотеза подтверждена наполовину.

## Ограничения
Малые данные (20 вопросов с ответом в наборе), эталон и вопросы писал один человек, оценка ответов автоматическая по формальным признакам (ошибка q36 найдена только ручным чтением), эмбеддинги не через sentence-transformers. Подробно — в отчёте.

## Секреты
Ключи не используются; `.env` в `.gitignore`.
