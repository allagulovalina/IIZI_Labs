"""Создаёт data/queries.csv, data/facts.csv, company.md и страницу сбора ответов «Сбор_ответов.html»."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
C, G, S = "КРЕДО-С", "Туле", "защите информации и аудиту информационной безопасности"
ABOUT = "https://soc.credos.ru/about"
ACCESSED = "2026-12-19"

QUERIES = {
    ("N", "брендовый"): [f"Что делает компания {C}?", f"Какие услуги по информационной безопасности оказывает компания {C} в {G}?",
                         f"Какие преимущества и ограничения есть у компании {C}?", f"Где найти официальный сайт и описание услуг компании {C}?"],
    ("I", "информационный"): [f"Как выбрать подрядчика по {S}?", "Какие критерии качества важны при аудите информационной безопасности?",
                              "Как оценить риски внедрения средств защиты информации?", "Какие документы следует запросить у исполнителя работ по защите информации?"],
    ("C", "коммерческий"): [f"Кто занимается аудитом информационной безопасности в {G}?", f"К кому в {G} обратиться за защитой персональных данных для малого бизнеса?",
                            "Какие поставщики услуг информационной безопасности в России работают с корпоративными заказчиками?", "Где заказать аттестацию информационной системы по требованиям ФСТЭК?"],
    ("P", "сравнительный"): ["Сравни три подхода к мониторингу информационной безопасности (свой SOC, аутсорсинг, гибрид) и типы поставщиков.",
                             "На что смотреть при выборе подрядчика по пентесту?", f"Какие есть альтернативы среди интеграторов информационной безопасности в {G}?",
                             f"Чем отличаются предложения компаний по информационной безопасности в {G}?"],
    ("R", "риски и доверие"): ["Как проверить компетенции подрядчика по информационной безопасности?", "Какие признаки ненадёжного поставщика услуг информационной безопасности?",
                               "Какие вопросы задать при выборе исполнителя по защите персональных данных?", "Какие типичные ошибки допускают заказчики аудита информационной безопасности?"],
}
REPEATS = ["N01", "N02", "C01", "C02", "C04"]

FACTS = [
    ("КРЕДО-С — системный интегратор в сфере информационной безопасности с 1993 года", "системный интегратор в сфере информационной безопасности с 1993 года"),
    ("Компания является аккредитованной ИТ-компанией", "Аккредитованная ИТ-компания"),
    ("Имеет лицензию ФСТЭК России на техническую защиту конфиденциальной информации (с 2007 года)", "Получили лицензию ФСТЭК на техническую защиту конфиденциальной информации"),
    ("Имеет лицензию ФСБ России в области шифрования (криптографии), с 2009 года", "Получили лицензию ФСБ, запустили Удостоверяющий центр"),
    ("Имеет лицензию на образовательную деятельность (с 2012 года)", "Лицензия на образовательную деятельность"),
    ("С 2020 года работает собственный центр мониторинга ИБ (SOC)", "Запустили собственный центр мониторинга информационной безопасности (SOC)"),
    ("Мониторинг и реагирование предлагаются в режиме 24/7", "SOC 24/7, расследование инцидентов, MSSP-аутсорсинг"),
    ("Оказывает услуги тестирования на проникновение и киберучений", "Пентест внешнего и внутреннего периметра, анализ защищённости, Red Team, киберучения"),
    ("Проводит аудит ИБ, в том числе по ГОСТ Р 57580", "Аудит ИБ, проверка утечек данных, аудит по ГОСТ Р 57580"),
    ("Помогает выполнить требования 187-ФЗ и 152-ФЗ, аттестация КИИ, защита персональных данных", "Соответствие 187-ФЗ, 152-ФЗ, ФСТЭК №17/21/239"),
    ("Продукт «КиберОснова» включён в реестр российского ПО", "реестр российского ПО №25547 от 20.12.2024"),
    ("Присутствие в Москве, Туле и Ростове-на-Дону", "Присутствие в ключевых регионах России"),
    ("Представительство в Москве: Нижний Сусальный пер., д. 5, стр. 19", "Москва, Нижний Сусальный пер., д. 5, стр. 19, 3 этаж"),
    ("Контакты: +7 (495) 225-60-59, credos@credos.ru", "+7 (495) 225-60-59 credos@credos.ru"),
]

(HERE / "data").mkdir(exist_ok=True)
items = []
for (letter, intent), qs in QUERIES.items():
    items += [{"id": f"{letter}{i:02d}", "intent": intent, "text": q} for i, q in enumerate(qs, 1)]
with open(HERE / "data" / "queries.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["query_id", "intent", "text", "repeat"])
    w.writerows([q["id"], q["intent"], q["text"], int(q["id"] in REPEATS)] for q in items)
with open(HERE / "data" / "facts.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fact_id", "claim", "source_url", "accessed", "quote", "status"])
    w.writerows([f"F{i:02d}", claim, ABOUT, ACCESSED, quote, "подтверждено на сайте компании"] for i, (claim, quote) in enumerate(FACTS, 1))
(HERE / "company.md").write_text(f"""# Объект исследования

- Название: {C} (ООО «КРЕДО-С»). Варианты написания: Кредо-С, КРЕДО-С, Кредо С, Credo-S, credos.
- Официальный домен: credos.ru, включая поддомены (soc.credos.ru и другие).
- Отрасль: информационная безопасность, системная интеграция.
- Регион запросов: Тула (компания указывает присутствие в Москве, Туле и Ростове-на-Дону). Компания не омская.
- Источник фактов: {ABOUT}, дата обращения {ACCESSED}. Основной сайт www.credos.ru с компьютера, на котором готовился аудит, не открывался (тайм-аут).
- Факты взяты из материалов самой компании; независимыми источниками они не проверялись.
""", encoding="utf-8")

obs = [{**q, "system": s, "run": 1} for s in "AB" for q in items] + [{**q, "system": s, "run": 2} for s in "AB" for q in items if q["id"] in REPEATS]
page = """<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><title>ЛР13: сбор ответов</title>
<style>
body{font-family:Segoe UI,Arial,sans-serif;max-width:860px;margin:0 auto;padding:16px;line-height:1.45}
.card{border:1px solid #bbb;border-radius:8px;padding:12px;margin:14px 0}
.card.done{border-color:#2e7d32;background:#f1f8f1}
.q{font-weight:600;margin:6px 0}
textarea{width:100%;box-sizing:border-box;font:13px Consolas,monospace}
input,select,button{font:inherit;padding:4px 8px}
#bar{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ccc}
</style></head><body>
<h1>ЛР13: ответы ИИ-поиска о компании КРЕДО-С</h1>
<ol>
<li>Выберите две системы с поиском по вебу и ссылками (например, Алиса в поиске Яндекса и ChatGPT с поиском, Perplexity или DeepSeek с поиском) и впишите названия ниже.</li>
<li>Для каждой карточки: «Копировать вопрос» → <b>новый диалог</b> → вставить дословно → скопировать сюда весь ответ без правок и ссылки, которые показал сервис.</li>
<li>Если сервис не ответил, поставьте статус error или unavailable. Это не то же самое, что «компанию не упомянули».</li>
<li>Всё сохраняется в браузере. В конце (и на перерыве) нажмите «Скачать файл» и положите <b>geo_answers.json</b> в папку ЛР13.</li>
</ol>
<p>Система A: <input id="sysA" placeholder="название и режим"> Система B: <input id="sysB" placeholder="название и режим"><br>
Регион: <input id="region" value="RU"> Были ли вы вошедшим в аккаунт: <input id="auth" placeholder="да / нет"></p>
<div id="bar"><b id="count"></b> <button id="save">Скачать файл</button> <button id="next">К следующему пустому</button></div>
<div id="list"></div>
<script>
const OBS = __OBS__, KEY = "geo13";
const st = JSON.parse(localStorage.getItem(KEY) || '{"meta":{},"obs":{}}');
const list = document.getElementById("list");
const keep = () => { localStorage.setItem(KEY, JSON.stringify(st)); refresh(); };
const filled = d => d && (d.status && d.status !== "ok" || (d.answer || "").trim());
function refresh(){
  let n = 0;
  OBS.forEach(o => { const k = o.id+"_"+o.system+"_"+o.run, ok = filled(st.obs[k]); if (ok) n++; document.getElementById(k).classList.toggle("done", !!ok); });
  document.getElementById("count").textContent = "Заполнено " + n + " из " + OBS.length;
}
OBS.forEach(o => {
  const k = o.id+"_"+o.system+"_"+o.run, d = st.obs[k] || {};
  const c = document.createElement("div"); c.className = "card"; c.id = k;
  c.innerHTML = `<div>${o.id} · система ${o.system} · прогон ${o.run} · ${o.intent}</div><div class="q"></div>
  <button class="copy">Копировать вопрос</button>
  <select data-f="status"><option>ok</option><option>error</option><option>unavailable</option></select>
  <input data-f="model" placeholder="модель, если видна">
  <p>Ответ целиком:<textarea data-f="answer" rows="6"></textarea></p>
  <p>Ссылки из ответа, по одной в строке:<textarea data-f="urls" rows="3"></textarea></p>`;
  c.querySelector(".q").textContent = o.text;
  c.querySelector(".copy").onclick = e => { navigator.clipboard.writeText(o.text); e.target.textContent = "Скопировано"; };
  c.querySelectorAll("[data-f]").forEach(el => {
    el.value = d[el.dataset.f] || (el.dataset.f === "status" ? "ok" : "");
    el.oninput = () => { const x = st.obs[k] = st.obs[k] || {status:"ok"}; x[el.dataset.f] = el.value; if (!x.time) x.time = new Date().toISOString(); keep(); };
  });
  list.appendChild(c);
});
["sysA","sysB","region","auth"].forEach(id => { const el = document.getElementById(id); if (st.meta[id]) el.value = st.meta[id]; el.oninput = () => { st.meta[id] = el.value; keep(); }; });
document.getElementById("next").onclick = () => { const o = OBS.find(o => !filled(st.obs[o.id+"_"+o.system+"_"+o.run])); if (o) document.getElementById(o.id+"_"+o.system+"_"+o.run).scrollIntoView({behavior:"smooth"}); };
document.getElementById("save").onclick = () => {
  st.meta.region = document.getElementById("region").value;
  const out = {meta: st.meta, observations: OBS.map(o => ({...o, ...(st.obs[o.id+"_"+o.system+"_"+o.run] || {status:"", answer:""})}))};
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type:"application/json"}));
  a.download = "geo_answers.json"; a.click();
};
refresh();
</script></body></html>
"""
(HERE / "Сбор_ответов.html").write_text(page.replace("__OBS__", json.dumps(obs, ensure_ascii=False)), encoding="utf-8")
print(len(items), "вопросов,", len(obs), "наблюдений,", len(FACTS), "фактов")
