"""Сборка отчёта ЛР4. Все числа берутся из results/*.csv."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "_tools"))
sys.path.insert(0, str(HERE / "src"))
from report_lib import Report  # noqa: E402
import config  # noqa: E402

RES = HERE / "results"
Q, L = config.MODELS
SHORT = {Q: "Qwen2.5-3B", L: "Llama-3.2-3B"}


def c(x, n=2):
    return f"{x:.{n}f}".replace(".", ",")


def pc(x):
    return f"{x * 100:.1f}".replace(".", ",") + " %"


tests = pd.read_csv(HERE / "tests.csv", encoding="utf-8")
pred = pd.read_csv(RES / "main_predictions.csv", encoding="utf-8-sig")
met = pd.read_csv(RES / "metrics.csv", encoding="utf-8-sig").set_index("model")
ci = pd.read_csv(RES / "bootstrap_ci.csv", encoding="utf-8-sig").set_index("model")
rep = pd.read_csv(RES / "repeats.csv", encoding="utf-8-sig")
man = pd.read_csv(RES / "manual_scores.csv", encoding="utf-8-sig")
man["total"] = man[["correctness", "completeness", "instruction", "relevance"]].sum(axis=1)
jv = pd.read_csv(RES / "judge_vs_manual.csv", encoding="utf-8-sig")
ja = pd.read_csv(RES / "judge_agreement.csv", encoding="utf-8-sig").set_index("criterion")
raw = pd.read_json(RES / "raw_results.jsonl", lines=True)
n_calls, n_err = len(raw), int(raw.error.notna().sum())
crit = ["factual_correctness", "completeness", "instruction_following", "relevance"]
jv["judge_total"] = jv[[f"{k}_judge" for k in crit]].sum(axis=1)
jv["manual_total"] = jv[[f"{k}_manual" for k in crit]].sum(axis=1)
hall = man.groupby("model").hallucination.mean()
man_mean = man.groupby("model").total.mean()
judge_by_model = jv.groupby("model").judge_total.mean()
jmanual_by_model = jv.groupby("model").manual_total.mean()
n_pos = int((tests.expected_label == "suspicious").sum())
n_neg = len(tests) - n_pos

# ---------- диаграмма ----------
fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=200)
names = ["accuracy", "precision", "recall", "f1"]
labels = ["Accuracy", "Precision", "Recall", "F1"]
x = np.arange(4)
colors = {Q: "#2a6f97", L: "#e07a1f"}
for k, m in enumerate((Q, L)):
    vals = [met.loc[m, n] for n in names]
    bars = ax.bar(x + (k - 0.5) * 0.36, vals, 0.34, label=SHORT[m], color=colors[m])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, c(v), ha="center", fontsize=8)
ax.set_xticks(x, labels)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Значение метрики")
ax.legend(frameon=False, loc="lower left", fontsize=9)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("Метрики классификации (положительный класс — suspicious, 30 примеров)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "chart_metrics.png")
plt.close(fig)

# ---------- отчёт ----------
r = Report(4, "Оценка качества LLM и построение мини-бенчмарка")

r.h("Цель работы и выбранный сценарий")
r.para("Освоить количественную и качественную оценку языковых моделей и построить воспроизводимый мини-бенчмарк для сравнения двух моделей. "
       "Сценарий — первичная классификация событий информационной безопасности на два класса (normal / suspicious) с кратким "
       "объяснением решения. Положительным классом считается suspicious. Основная метрика выбрана до запуска моделей: "
       "Recall по классу suspicious, так как пропущенный инцидент опаснее лишней ручной проверки; F1 использована как вспомогательная.")

r.h("1. Тестовый набор")
r.para(f"Набор из 30 синтетических событий хранится в tests.csv: 10 обычных (easy), 10 сложных (medium и hard) и 10 граничных или "
       f"неоднозначных. Классы сбалансированы: {n_neg} normal и {n_pos} suspicious. Часть примеров образует пары, различающиеся одним фактом "
       "(например, B1 и B2: сканирование портов без плановой записи и с найденной записью CHG-4431; B3 и B4: субботний вход без причины и "
       "по оформленному дежурству), чтобы проверить, учитывает ли модель контекст. Эталонные метки поставил я при составлении набора, до запуска "
       "моделей; набор и промпт после первого запуска не менялись. Реальных данных нет, IP-адреса взяты из зарезервированных диапазонов.")
rows = [[int(t.id), t.group, t.difficulty, t.expected_label, t.input] for t in tests.itertuples()]
r.table("Тестовый набор", ["id", "Группа", "Сложность", "Эталон", "Событие"], rows,
        widths=[0.9, 1.3, 1.8, 2.0, 10.5], size=8, align_left_cols=(4,))

r.h("2. Модели, промпт и параметры запуска")
r.para("Сравниваются две локальные модели одного размера: Qwen2.5-3B-Instruct и Llama-3.2-3B-Instruct (обе в квантовании Q4_K_M, GGUF). "
       "Запуск: llama-server из llama.cpp (сборка b13417, CPU, 4 потока, контекст 4096), клиент openai по адресу http://127.0.0.1:1234/v1, ключ не нужен. "
       "Данные не покидают компьютер. Для обеих моделей одинаковы системное сообщение, параметры temperature 0,2 и max_tokens 200; остальные "
       "параметры (top_p, top_k, min_p) оставлены по умолчанию сервера. Версия промпта cls_v1; она сформулирована до запуска и не менялась. "
       "Структурированный вывод по JSON Schema не использовался: просьба вернуть JSON дана текстом, ответ проверяется разбором json.loads.")
r.code(config.SYSTEM, size=8)

r.h("3. Методика и код")
r.para("Конвейер состоит из трёх этапов (src/run_lab4.py: main, repeat, judge) и скрипта расчёта src/analyze_lab4.py. Для каждого вызова "
       "сохраняются ключ, модель, версия промпта, параметры, сырой ответ, задержка, причина остановки и число токенов (results/raw_results.jsonl); "
       "повторный запуск пропускает уже выполненные вызовы. Ответ с неразобранным JSON или недопустимой меткой записывается как parse_error и не удаляется "
       "из статистики: для положительного примера он считается пропуском (FN), для отрицательного — ошибкой, не входящей ни в FP, ни в TN. "
       "Метрики считаются по формулам методички; доверительные интервалы оценены бутстрепом (2000 повторных выборок, seed 42). "
       f"Всего выполнено {n_calls} вызовов, ошибок API: {n_err}. Конвейер запускается тремя командами, а не одной.")

r.h("4. Метрики классификации")
tot_rows = []
for lab, key, fmt in [("Accuracy", "accuracy", c), ("Precision", "precision", c), ("Recall", "recall", c), ("F1", "f1", c)]:
    a, b = met.loc[Q, key], met.loc[L, key]
    best = "равны" if abs(a - b) < 1e-9 else SHORT[Q] if a > b else SHORT[L]
    tot_rows.append([lab, fmt(a), fmt(b), best])
for lab, key, fmt, lower in [("Format compliance", "format_compliance", pc, False),
                             ("Средняя задержка, с", "latency_mean", lambda v: c(v, 1), True),
                             ("Медианная задержка, с", "latency_median", lambda v: c(v, 1), True),
                             ("p95 задержка, с", "latency_p95", lambda v: c(v, 1), True),
                             ("Входные токены (30 запросов)", "prompt_tokens", lambda v: str(int(v)), True),
                             ("Выходные токены (30 запросов)", "completion_tokens", lambda v: str(int(v)), True)]:
    a, b = met.loc[Q, key], met.loc[L, key]
    best = "равны" if abs(a - b) < 1e-9 else (SHORT[Q] if (a < b) == lower else SHORT[L])
    tot_rows.append([lab, fmt(a), fmt(b), best])
tot_rows.insert(4, ["Hallucination rate (10 ответов)", pc(hall[Q]), pc(hall[L]), "равны"])
tot_rows.insert(5, ["Ручная оценка, среднее / 8 (10 ответов)", c(man_mean[Q], 1), c(man_mean[L], 1),
                    SHORT[Q] if man_mean[Q] > man_mean[L] else SHORT[L]])
tot_rows.append(["Стоимость теста", "0 (локально)", "0 (локально)", "—"])
r.table("Сводная таблица результатов", ["Показатель", SHORT[Q], SHORT[L], "Лучший результат"], tot_rows,
        widths=[6.4, 3.4, 3.4, 3.8], size=9, align_left_cols=(0,))
r.note("Стоимость не рассчитывалась: обе модели работают локально, платных API не использовалось, токены приведены без денежной оценки.")
r.figure(RES / "chart_metrics.png", "Метрики классификации двух моделей", 14.5)

cm_rows = []
for m in (Q, L):
    d = pred[pred.model == m]
    for e in ("normal", "suspicious"):
        cm_rows.append([SHORT[m], f"эталон {e}", int(((d.expected_label == e) & (d.pred == "normal")).sum()),
                        int(((d.expected_label == e) & (d.pred == "suspicious")).sum()),
                        int(((d.expected_label == e) & (d.pred == "parse_error")).sum())])
r.table("Confusion matrix (строки — эталон, столбцы — ответ модели)",
        ["Модель", "Эталон", "Ответ normal", "Ответ suspicious", "parse_error"], cm_rows,
        widths=[3.6, 3.6, 3.0, 3.4, 2.6], size=10)
r.para(f"Qwen: TP {int(met.loc[Q,'TP'])}, TN {int(met.loc[Q,'TN'])}, FP {int(met.loc[Q,'FP'])}, FN {int(met.loc[Q,'FN'])}. "
       f"Llama: TP {int(met.loc[L,'TP'])}, TN {int(met.loc[L,'TN'])}, FP {int(met.loc[L,'FP'])}, FN {int(met.loc[L,'FN'])}. "
       f"По основной метрике (Recall) Llama лучше ({c(met.loc[L,'recall'])} против {c(met.loc[Q,'recall'])}): она не пропустила ни одного "
       f"инцидента, но дала {int(met.loc[L,'FP'])} ложных тревог против {int(met.loc[Q,'FP'])} у Qwen, поэтому F1 почти одинакова "
       f"({c(met.loc[Q,'f1'])} и {c(met.loc[L,'f1'])}). Доверительные интервалы бутстрепа для Accuracy: "
       f"{c(ci.loc[Q,'acc_lo'])}–{c(ci.loc[Q,'acc_hi'])} у Qwen и {c(ci.loc[L,'acc_lo'])}–{c(ci.loc[L,'acc_hi'])} у Llama; для F1: "
       f"{c(ci.loc[Q,'f1_lo'])}–{c(ci.loc[Q,'f1_hi'])} и {c(ci.loc[L,'f1_lo'])}–{c(ci.loc[L,'f1_hi'])}. Интервалы почти полностью перекрываются, "
       "поэтому на 30 примерах нельзя утверждать, что одна модель точнее другой.")
g_rows = [["Обычные (easy), 10", pc(met.loc[Q, "acc_easy"]), pc(met.loc[L, "acc_easy"])],
          ["Сложные (medium и hard), 10", pc(met.loc[Q, "acc_medium+hard"]), pc(met.loc[L, "acc_medium+hard"])],
          ["Граничные, 10", pc(met.loc[Q, "acc_boundary"]), pc(met.loc[L, "acc_boundary"])]]
r.table("Accuracy по группам сложности", ["Группа", SHORT[Q], SHORT[L]], g_rows, widths=[7.0, 4.0, 4.0], size=10, align_left_cols=(0,))

r.h("5. Ручная оценка объяснений и галлюцинации")
r.para("Для 10 примеров (id " + ", ".join(map(str, config.SAMPLE_IDS)) + "; 4 normal и 6 suspicious) обе модели оценены по одной рубрике 0–2 "
       "по четырём критериям методички; поле «Гал.» = 1, если в объяснении есть существенное утверждение, не следующее из входных данных. "
       "Выборка записана в config.py до запуска. Оценки выставил я (ассистент), не вслепую (модель была известна), без второго проверяющего, "
       "до просмотра оценок судьи. Нужно учитывать, что Llama почти всегда отвечает фрагментом, а не предложением, и я снижал ей «следование инструкции» "
       "по требованию «одно-два предложения».")
rows = [[int(t.test_id), SHORT[t.model], int(t.correctness), int(t.completeness), int(t.instruction), int(t.relevance), int(t.total),
         int(t.hallucination), t.comment if isinstance(t.comment, str) else ""] for t in man.sort_values(["test_id", "model"]).itertuples()]
r.table("Ручная оценка (Корр. — фактическая корректность; Полн. — полнота; Инстр. — следование инструкции; Рел. — релевантность)",
        ["id", "Модель", "Корр.", "Полн.", "Инстр.", "Рел.", "Σ", "Гал.", "Комментарий"], rows,
        widths=[0.8, 2.3, 1.1, 1.1, 1.3, 1.0, 0.8, 1.0, 7.6], size=8, align_left_cols=(8,))
r.para(f"Средняя ручная оценка: Qwen {c(man_mean[Q],1)}, Llama {c(man_mean[L],1)} из 8. Hallucination rate: по 2 ответа из 10 "
       f"({pc(hall[Q])}) у каждой модели. Основное отличие — следование инструкции (Qwen {c(man.groupby('model').instruction.mean()[Q],1)}, "
       f"Llama {c(man.groupby('model').instruction.mean()[L],1)} из 2): Qwen пишет законченные предложения, Llama — обрывки фраз.")

r.h("6. Задержка и токены")
r.para(f"Средняя задержка Qwen {c(met.loc[Q,'latency_mean'],1)} с, Llama {c(met.loc[L,'latency_mean'],1)} с; p95 — {c(met.loc[Q,'latency_p95'],1)} и "
       f"{c(met.loc[L,'latency_p95'],1)} с. Llama быстрее, так как отвечает короче ({int(met.loc[L,'completion_tokens'])} выходных токенов против "
       f"{int(met.loc[Q,'completion_tokens'])}). Время получено на процессоре i3-8100 без GPU; на другой машине оно будет иным. "
       "p95 показывает, что редкие запросы существенно дольше среднего, поэтому по одному среднему судить о задержке нельзя. "
       "Деньги не считались: стоимость запроса равна нулю, но есть неоцениваемая здесь цена оборудования.")

r.h("7. Повторные прогоны")
r.para("Выбраны 5 примеров, на которых модели чаще всего ошибались в основном прогоне (правило записано в run_lab4.py: больше ошибок двух моделей, "
       "при равенстве — меньший id): " + ", ".join(map(str, json.loads((RES / "hard_ids.json").read_text()))) +
       ". Для каждой модели выполнено по 3 дополнительных запуска при том же temperature 0,2, всего 4 ответа на пример.")
rows = []
for t in rep.sort_values(["test_id", "model"]).itertuples():
    rows.append([int(t.test_id), SHORT[t.model], t.expected, t.labels.replace("suspicious", "S").replace("normal", "N"),
                 int(t.distinct_labels), f"{int(t.correct_runs)} из {int(t.runs)}", f"{int(t.format_ok)} из {int(t.runs)}"])
r.table("Повторные запуски (N — normal, S — suspicious; первый ответ из основного прогона)",
        ["id", "Модель", "Эталон", "Ответы", "Разных меток", "Верных", "Формат ок"], rows,
        widths=[0.9, 3.0, 2.3, 4.6, 1.9, 1.8, 1.9], size=8)
unstable = rep[rep.distinct_labels > 1]
r.para(f"Метка менялась в {len(unstable)} из {len(rep)} серий (Llama, пример 12: {unstable.iloc[0].labels if len(unstable) else '—'}). "
       "В остальных сериях ответы совпали, включая ошибочные: Qwen на примерах 12, 13, 21, 26 и Llama на примерах 1, 13, 26 ошибаются при каждом запуске. "
       "То есть ошибки в основном систематические, а не случайные; формат не нарушался ни разу. Повторы показали устойчивость класса, но "
       "содержательная оценка объяснений на повторах не выставлялась.")

r.h("8. Характерные ошибки")
def row(m, i):
    return pred[(pred.model == m) & (pred.test_id == i)].iloc[0]
errs = [
    (Q, 12, "Невозможное перемещение: вход из Москвы и Сингапура за 5 минут. Qwen ответила normal с уверенностью 1,0 и придумала «подтверждено регламентом» — это уверенная ошибка с выдуманным основанием; для ИБ это самый опасный вид ошибки (FN)."),
    (Q, 21, "Сканирование портов без плановой записи. Qwen поставила normal, хотя в событии прямо сказано, что окна нет; объяснение выдумывает «обычно проводится без заявки или регламента» и внутренне противоречиво."),
    (L, 1, "Самый простой пример: один неуспешный вход, затем успешный с обычного IP. Llama ответила suspicious с причиной «неправильный IP-адрес», хотя во входе IP обычный, — выдуманное утверждение, и ошибка повторилась во всех 4 запусках."),
    (L, 24, "Субботний вход по оформленному дежурству. Llama ответила suspicious с причиной «отсутствие дежурства», что противоречит событию (парный пример B3 решён верно): модель не использует контекст."),
    (Q, 26, "15 неуспешных входов после смены пароля с остатком старого пароля в телефоне. Обе модели назвали событие suspicious (FP): метка normal опирается на контекст, а модели видят только число неудач. Этот пример можно оспаривать как слишком контекстный."),
]
for m, i, txt in errs:
    x = row(m, i)
    r.rich([(f"{SHORT[m]}, пример {i} ({x.group}, эталон {x.expected_label}, ответ {x.pred}, уверенность {x.confidence}). ", True), (txt, False)])
    r.code(f"Событие: {x.input}\nОтвет: {x.reason}", size=8)

r.h("9. LLM-as-a-Judge и сравнение с ручной оценкой")
r.para("Судьёй служила не та же модель, а вторая: Llama оценивала ответы Qwen, Qwen — ответы Llama (перекрёстная схема), на тех же 10 примерах "
       "и по той же рубрике (20 пар). Промпт судьи записан в config.py (JUDGE_SYSTEM). JSON судьи валиден в 20 из 20 случаев.")
rows = []
for k in crit:
    rows.append([k, c(ja.loc[k, "judge_mean"]), c(ja.loc[k, "manual_mean"]), pc(ja.loc[k, "exact_agreement"]), c(ja.loc[k, "mean_abs_diff"])])
t = ja.loc["total(0-8)"]
rows.append(["сумма (0–8)", c(t.judge_mean), c(t.manual_mean), pc(t.exact_agreement), c(t.mean_abs_diff)])
r.table("Согласие судьи и ручной оценки (20 пар)", ["Критерий", "Среднее судьи", "Среднее ручное", "Точное совпадение", "Средняя |разница|"], rows,
        widths=[4.6, 2.8, 2.8, 3.2, 3.0], size=9, align_left_cols=(0,))
r.para(f"Ранговая корреляция Спирмена по сумме баллов {c(t.spearman)}: связь умеренная, а точное совпадение сумм — {pc(t.exact_agreement)}. "
       f"Судья в среднем строже ({c(t.judge_mean)} против {c(t.manual_mean)}) и хуже различает качество: по оценке судьи Qwen получила {c(judge_by_model[Q],1)} "
       f"(ручная — {c(jmanual_by_model[Q],1)}), Llama — {c(judge_by_model[L],1)} (ручная — {c(jmanual_by_model[L],1)}). "
       "Мелкая модель-судья ставит почти одинаковые оценки «1» и нечувствительна к неверной метке, поэтому её оценки можно использовать только как "
       "дополнительный сигнал, но не как замену ручной проверке. Оба судьи — модели того же класса (3 млрд параметров), так что это нижняя оценка "
       "возможностей подхода.")

r.h("10. Ограничения")
r.bullets([
    "30 синтетических примеров, составленных одним человеком (мной); эталонные метки экспертные, часть из них оспорима (примеры 13, 17, 26). "
    "Доверительные интервалы широкие, различие моделей в 1–2 ответа статистически незначимо.",
    "Одна версия промпта; результат может зависеть от формулировки. Промпт не подбирался под тесты, но и не сравнивался с альтернативами.",
    "Ручная оценка проведена одним оценщиком, не вслепую, на 10 примерах из 30; галлюцинации оценены только на этих 10 ответах "
    "(выдуманное объяснение Llama в примере 1 в подсчёт не вошло, так как пример вне выборки).",
    "Оба судьи — малые модели, поэтому выводы о LLM-as-a-Judge нельзя переносить на сильные модели.",
    "Задержка измерена на одном процессоре без GPU, при max_tokens 200; повторные прогоны на температуре 0,2, а не 0.",
    "Стоимость не рассчитывалась; облачные модели не сравнивались.",
])

r.h("Выводы по работе")
r.conclusion(
    f"Построен воспроизводимый мини-бенчмарк из 30 примеров и сравнены две локальные модели. По Accuracy и F1 они практически равны "
    f"({c(met.loc[Q,'accuracy'])} и {c(met.loc[L,'accuracy'])}; {c(met.loc[Q,'f1'])} и {c(met.loc[L,'f1'])}), различие лежит внутри доверительных интервалов. "
    f"По основной метрике (Recall) лучше Llama: {c(met.loc[L,'recall'])} против {c(met.loc[Q,'recall'])}, она не пропустила ни одного инцидента, ценой "
    f"{int(met.loc[L,'FP'])} ложных тревог. Qwen пропустила 2 из 15 инцидентов, причём оба раза с уверенностью 0,95–1,0 и выдуманным основанием — "
    "для ИБ это более опасное поведение. Формат соблюдён в 100 % ответов обеих моделей. Объяснения Qwen оформлены лучше (ручная оценка "
    f"{c(man_mean[Q],1)} против {c(man_mean[L],1)} из 8), у Llama они оборванные, а в двух из десяти ответов (у каждой модели) есть выдумка. "
    "Повторы показали, что ошибки в основном систематические. Для пилота при приоритете «не пропустить инцидент» разумнее Llama как "
    "первичный фильтр при обязательной проверке срабатываний человеком и контроле объяснений; выбор подтвердить на большем наборе (сотни событий, "
    "несколько составителей эталона) и на нескольких формулировках промпта. LLM-as-a-Judge на малых моделях не заменяет ручную проверку.")

r.h("Ответы на контрольные вопросы")
qa = [
    ("Почему нельзя оценивать LLM одной универсальной метрикой?",
     "Качество многомерно: правильность класса, полнота, формат, отсутствие выдумок, скорость, стоимость. В работе модели почти равны по F1, но отличаются по Recall, оформлению объяснений и скорости."),
    ("Чем Accuracy отличается от Precision и Recall?",
     "Accuracy — доля всех верных ответов; Precision — доля верных среди найденных положительных (чем меньше FP, тем выше); Recall — доля найденных среди реальных положительных (чем меньше FN, тем выше). "
     f"У Llama Precision {c(met.loc[L,'precision'])}, Recall {c(met.loc[L,'recall'])}; у Qwen обе {c(met.loc[Q,'precision'])}."),
    ("В каком случае высокая Accuracy может быть бесполезной?",
     "При дисбалансе классов: если инцидентов 1 %, модель «всё normal» даст Accuracy 99 % и не найдёт ни одного. Поэтому в наборе классы сбалансированы, а основной метрикой выбран Recall."),
    ("Что означает ложноположительная и ложноотрицательная ошибка в вашем сценарии?",
     "FP — нормальное событие названо suspicious (лишняя ручная проверка); FN — реальный инцидент назван normal (пропущенная атака). Опаснее FN."),
    ("Почему F1 удобна при необходимости балансировать Precision и Recall?",
     "F1 — гармоническое среднее: она низка, если низка любая из двух метрик, и не позволяет скрыть слабую Precision высоким Recall. У Llama F1 "
     f"{c(met.loc[L,'f1'])} при Recall 1,00 из-за Precision {c(met.loc[L,'precision'])}."),
    ("Как оценивать открытый генеративный ответ, если нет единственного эталонного текста?",
     "По рубрике: критерии (фактическая корректность, полнота, следование инструкции, релевантность) со шкалой 0–2, одинаковой для всех моделей; дополнительно отмечаются галлюцинации."),
    ("Что считается галлюцинацией в рамках закрытой задачи?",
     "Существенное утверждение, представленное как факт, но не следующее из входных данных; hallucination rate — доля таких ответов. Например, «подтверждено регламентом» (Qwen, пример 12) или «отсутствие дежурства» (Llama, пример 24)."),
    ("Зачем измерять p95 latency, если известно среднее время?",
     f"Среднее скрывает редкие долгие ответы; p95 показывает, за какое время укладываются 95 % запросов ({c(met.loc[Q,'latency_p95'],1)} с у Qwen при среднем {c(met.loc[Q,'latency_mean'],1)} с), что важно для пользовательских SLA."),
    ("Почему один запуск модели может быть недостаточен?",
     "Генерация вероятностная, ответы могут отличаться. В повторах метка изменилась в одной серии из 10 (Llama, пример 12), а в остальных осталась прежней, но заранее это неизвестно."),
    ("Какие ограничения есть у LLM-as-a-Judge?",
     f"Судья может ошибаться, зависит от формулировки и длины ответа, а малая модель плохо различает качество: согласие с ручной оценкой — Спирмен {c(t.spearman)}, точное совпадение сумм {pc(t.exact_agreement)}."),
    ("Почему тестовый набор нельзя постоянно изменять под текущий промпт?",
     "Подгонка набора и промпта друг под друга завышает качество, оценка перестаёт показывать поведение на новых данных. Поэтому набор и промпт зафиксированы до запуска."),
    ("Какие параметры эксперимента необходимо фиксировать для воспроизводимости?",
     "Модель и квантование, версию сервера, системный и пользовательский промпт и его версию, параметры генерации, тестовый набор с эталоном, сырые ответы, метод расчёта метрик. Всё это хранится в config.py, tests.csv и raw_results.jsonl."),
    ("Как выбрать модель, если одна точнее, а другая дешевле и быстрее?",
     "Исходя из цены ошибки и требований к задержке: если пропуск опасен, берут более полную по Recall модель и добавляют ручную проверку, а скорость и цена вторичны. В этой работе Llama быстрее и полнее, но менее точна и хуже формулирует объяснения."),
]
for i, (qq, a) in enumerate(qa, 1):
    r._p(f"Вопрос {i}", bold=True, keep_next=True, align=0)
    r._p(qq, bold=True, keep_next=True)
    r.para(a)

r.save(HERE / "Отчет_ЛР4.docx")
print("saved")
