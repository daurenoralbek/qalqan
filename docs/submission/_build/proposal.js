// Қалқан — проектное предложение (proposal) для внутреннего отбора ОВПО и комиссии конкурса.
// Разделы следуют критериям оценки из п. 7 Положения; в конце — перечень материалов по п. 8
// и таблица «критерий → где показано». Две версии: RU и EN.
//   node proposal.js <папка вывода>
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType,
  AlignmentType, BorderStyle, LevelFormat, PageNumber, Footer, ExternalHyperlink,
} = require("docx");

const OUT_DIR = process.argv[2] || ".";
const BLUE = "1C5CAB", INK = "0B0B0B", INK2 = "52514E", RULE = "C9C8C2", TINT = "EEF4FC";
const FONT = "Calibri";
const PAGE_W = 11906, MARGIN = 1134, CW = PAGE_W - 2 * MARGIN;
const REPO = "https://github.com/daurenoralbek/qalqan";

const r = (text, o = {}) => new TextRun({ text, font: FONT, size: o.size || 21, bold: o.bold, italics: o.italics,
  color: o.color || INK });
const runs = (parts) => (Array.isArray(parts) ? parts : [parts]).map(x => typeof x === "string" ? r(x) : r(x[0], x[1]));
const P = (parts, o = {}) => new Paragraph({ spacing: { after: o.after ?? 100, line: 264 }, alignment: o.align,
  keepNext: o.keepNext, children: runs(parts) });
const B = (parts) => new Paragraph({ numbering: { reference: "b", level: 0 }, spacing: { after: 50, line: 264 },
  children: runs(parts) });
const H1 = (t) => new Paragraph({ keepNext: true, keepLines: true, spacing: { before: 200, after: 90 },
  children: [new TextRun({ text: t, font: FONT, size: 28, bold: true, color: BLUE })] });

function table(head, rows, widths, o = {}) {
  const tot = widths.reduce((a, b) => a + b, 0);
  const w = widths.map(x => Math.round(CW * x / tot));
  w[w.length - 1] = CW - w.slice(0, -1).reduce((a, b) => a + b, 0);
  const border = { style: BorderStyle.SINGLE, size: 4, color: RULE };
  const cell = (t, i, isHead, bold, keep) => new TableCell({
    width: { size: w[i], type: WidthType.DXA },
    shading: isHead ? { type: ShadingType.CLEAR, color: "auto", fill: TINT } : undefined,
    margins: { top: 40, bottom: 40, left: 90, right: 90 },
    children: [new Paragraph({ alignment: i === 0 || o.left ? AlignmentType.LEFT : AlignmentType.CENTER,
      keepNext: keep, children: [r(String(t), { size: 18, bold: isHead || bold })] })],
  });
  // o.keep — короткая таблица не рвётся между страницами: каждая строка держится за следующую
  const rowsOut = rows.map((row, k) => new TableRow({ cantSplit: true,
    children: row.map((t, i) => cell(t, i, false, o.boldFirst && i === 0, o.keep && k < rows.length - 1)) }));
  const hdr = head ? [new TableRow({ tableHeader: true, cantSplit: true, children: head.map((t, i) => cell(t, i, true, false, !!o.keep)) })] : [];
  return [new Table({
    width: { size: CW, type: WidthType.DXA }, columnWidths: w,
    borders: { top: border, bottom: border, left: border, right: border, insideHorizontal: border, insideVertical: border },
    rows: [...hdr, ...rowsOut],
  }), new Paragraph({ spacing: { after: 100 }, children: [] })];
}

// ─────────────────────────────────────────────────────────────────────────
const RU = {
  file: "Qalqan_proposal_RU.docx",
  docTitle: "Қалқан — проектное предложение",
  kicker: "Проектное предложение (proposal)",
  subtitle: "Детектор мошеннических звонков, который предупреждает во время разговора — до того, как человек " +
    "продиктует код. Казахский, русский и смешанная речь.",
  footer: "Қалқан — проектное предложение · стр. ",
  info: [
    ["Конкурс", "Второй Республиканский конкурс студенческих проектов и исследований (АБРК, ГКБ, КБТУ, NU), 2026"],
    ["Трек", "AI for Finance — антифрод; противодействие онлайн-мошенничеству"],
    ["Тип проекта (п. 7 Положения)", "MVP / прототип с демо"],
    ["Автор", "Dauren Oralbek, 4 курс, Statistics and Data Science, SDU University"],
    ["Научный руководитель", "Kuralay Apseit, координатор программы (преподаватель), SDU University"],
    ["Готовность", "TRL 4 — прототип проверен на синтетическом корпусе и на реальных публичных записях звонков"],
    ["Код и демо", "github.com/daurenoralbek/qalqan · демо-приложение (локально или в Google Colab) · видео: [ссылка]"],
  ],
  sections: [
    ["1. Кратко", [
      P(["Телефонное мошенничество — 22% из 80 871 инцидента, зафиксированного Антифрод-центром Национального Банка РК. " +
        "Сегодня инцидент разбирают после того, как человек уже продиктовал код или перевёл деньги. ",
        ["Қалқан", { bold: true }], " слушает разговор, переводит речь в текст и после каждой реплики пересчитывает " +
        "риск по всему сказанному. Цель — предупредить на стадии давления, до запроса кода, перевода или установки " +
        "программы удалённого доступа. Прототип работает на казахском, русском и смешанной речи: на отложенном тесте " +
        "тревога звучит до целевого действия в 85% случаев (правила на ключевых словах — 36%), на реальных звонках " +
        "ROC AUC 0.67–0.91 против 0.50 у правил."]),
    ]],
    ["2. Проблема и актуальность", [
      B([["Масштаб. ", { bold: true }], "Антифрод-центр НБ РК (на 01.01.2026): 80 871 инцидент с признаками мошенничества, " +
        "22% — телефонное мошенничество, 19% — фейковые инвестиции. Заблокировано 2,8 млрд ₸, возвращено пострадавшим " +
        "более 500 млн ₸ — это работа после инцидента."]),
      B([["Контур реактивный. ", { bold: true }], "Деньги уходят за минуты разговора; банк видит операцию, но не разговор, " +
        "в котором человека к ней подвели."]),
      B([["Схемы меняются каждый месяц. ", { bold: true }], "2026: SMS-бомбинг + «Антиспам», «курьер» с кодом, " +
        "«номер медицинской декларации», вербовка дропперов, клонирование голоса. Правила на ключевых словах за ними " +
        "не успевают: в нашей проверке они не распознали ни один из 4 реальных звонков мошенников жителям Казахстана."]),
      B([["Казахский язык. ", { bold: true }], "Инструментов и открытых данных для распознавания мошенничества " +
        "в казахской и смешанной речи нет; пострадать больше рискуют пожилые и казахоязычные клиенты."]),
    ]],
    ["3. Цель и задачи", [
      P([["Цель: ", { bold: true }], "система, которая во время звонка предупреждает клиента о мошенничестве раньше, " +
        "чем он выполнит действие, ведущее к потере денег."]),
      P("Задачи — все выполнены на уровне прототипа:", { after: 40 }),
      B("таксономия схем по официальным публикациям ведомств РК 2026 года (НБ РК, Генпрокуратура, МВД, ЕНПФ, Минздрав, АФМ);"),
      B("открытый синтетический корпус диалогов без персональных данных — казахский, русский, смешанная речь;"),
      B("инкрементальный детектор, который оценивает риск после каждой реплики;"),
      B("проверка на реальных звонках и сравнение с правилами на ключевых словах;"),
      B("федеративное обучение: банки обучают общую модель, не передавая записи разговоров;"),
      B("демо с живым звонком: микрофон → распознавание речи → риск в реальном времени."),
    ]],
    ["4. Решение", [
      P([["Как работает: ", { bold: true }], "звонок → распознавание речи (двуязычная модель NVIDIA FastConformer, казахский " +
        "+ русский) → XLM-RoBERTa + LoRA оценивает вероятность мошенничества по всему сказанному → накопитель " +
        "сглаживает риск → при превышении порога — предупреждение с понятной причиной."]),
      B([["Раннее предупреждение. ", { bold: true }], "Метрика — не «мошеннический ли звонок целиком», а «успела ли " +
        "тревога прозвучать до запроса кода или перевода»."]),
      B([["Без ролей. ", { bold: true }], "Модели не нужно знать, кто говорит: работает на сыром распознавании, один " +
        "микрофон на оба голоса."]),
      B([["Объяснимость. ", { bold: true }], "Рядом с риском — причина: «требуют не класть трубку», «просят код из SMS» " +
        "(23 красных флага таксономии)."]),
      B([["Данные без персональных данных. ", { bold: true }], "22 сценария в 11 темах (мошеннический и легитимный звонок " +
        "на одну тему), 2 501 формулировка на русском и казахском."]),
      B([["Приватность. ", { bold: true }], "Анализ на стороне банка или устройства; при федеративном обучении наружу " +
        "уходят только веса LoRA — 5,9 МБ за раунд."]),
    ]],
    ["5. Новизна", [
      B("По нашим данным, первый в Казахстане разговорный детектор мошенничества с ранним предупреждением на казахском и смешанной речи."),
      B("Открытый корпус и метрика «тревога до целевого действия» вместо классификации звонка целиком."),
      B("Метод поиска артефактов синтетических данных: три найдены и устранены (тема звонка, повтор формулировок, " +
        "вежливость), каждый теперь проверяется автоматически. Устранение последнего снизило метрику на собственном " +
        "тесте (0.85 → 0.81) и подняло её на реальных звонках — проверка на честность."),
      B("Федеративная схема на LoRA для банков РК: 0,5% обучаемых параметров, обмен весами вместо записей."),
    ]],
    ["6. Результаты (TRL 4)", [
      P("ROC AUC на реальных звонках и показатели отложенного теста — средние по трём запускам обучения; реальные звонки " +
        "модель не видела ни при обучении, ни при выборе порога. Федеративный эксперимент — на отложенном синтетическом тесте.", { after: 60, keepNext: true }),
      ...table(["Показатель", "Қалқан", "Сравнение"], [
        ["Реальный вишинг (FSS Кореи → ru), ROC AUC", "0.799", "правила 0.505"],
        ["Реальные скам-звонки против звонков в банк, ROC AUC", "0.910", "правила 0.505"],
        ["Скам против легитимного звонка на ту же тему (самый трудный), ROC AUC", "0.670", "правила 0.505"],
        ["Те же звонки, переведённые на казахский (ISSAI KazLLM), ROC AUC", "0.789", "правила 0.512"],
        ["Отложенный тест: тревога до запроса кода / перевода", "85%", "правила 36%"],
        ["Ложные тревоги при том же recall, что у правил", "0.1%", "правила 43%"],
        ["Федеративное обучение (банки видели разные схемы), ROC AUC", "FedAvg 0.756", "в одиночку 0.59–0.71; все данные вместе 0.824"],
        ["Распознавание казахской речи (FLEURS), ошибок по словам", "10.9%; телефонный канал 11.8%", "Whisper small 72.7%"],
        ["Живой звонок: от конца фразы до риска на экране", "1,1 с (ноутбук); 0,85 с (видеокарта)", "—"],
      ], [3.4, 1.5, 1.9]),
      P([["Честно о слабых местах: ", { bold: true }], "легитимный звонок на ту же тему различается хуже всего (0.67); порог " +
        "нужно калибровать на данных банка; момент тревоги на реальных звонках сильно зависит от того, где разрезаны " +
        "реплики, — нужна диаризация. Реальных казахоязычных записей мошеннических звонков в открытом доступе нет."]),
    ]],
    ["7. Интеграция и масштабирование", [
      B([["Точки интеграции: ", { bold: true }], "антифрод банка (входящие звонки на номера клиентов, по согласию), " +
        "оператор связи, мобильное приложение банка."]),
      B([["Нагрузка: ", { bold: true }], "на видеокарте T4 реплика 4 с распознаётся за 0,03 с, риск пересчитывается за 15–17 мс; " +
        "в прототипе приложение уже работает на облачной видеокарте, звук передаёт браузер. Ёмкость одного сервера " +
        "(сколько звонков параллельно) — измерить на пилоте."]),
      B([["Сеть банков: ", { bold: true }], "федерация через АБРК / Антифрод-центр НБ РК — общая модель без обмена " +
        "записями; новые схемы попадают в модель через дообучение у банка, который их встретил."]),
    ]],
    ["8. План реализации", [
      ...table(["Этап", "Срок", "Результат"], [
        ["Внутренний отбор SDU", "до 1 октября 2026", "Защита перед комиссией университета"],
        ["Подача в Оргкомитет", "до 20 октября 2026", "Пакет материалов по п. 8 Положения, видео-демо"],
        ["Финал", "10 ноября 2026, КБТУ", "Питч 5–7 минут и ответы на вопросы"],
        ["TRL 5", "Q4 2026 – Q1 2027", "Пилот с банком на обезличенных звонках колл-центра; калибровка порога; вычитка казахского носителями"],
        ["TRL 6", "Q2 2027", "Потоковое распознавание kk/ru (модели ISSAI), разделение говорящих, API для антифрода"],
        ["TRL 7", "H2 2027", "Пилот с клиентами через приложение банка или сеть оператора, с согласия клиента"],
        ["Сеть", "2028", "Федерация банков через АБРК / Антифрод-центр НБ РК"],
      ], [1.4, 1.6, 4.0], { boldFirst: true, left: true }),
    ]],
    ["9. Стоимость и ресурсы", [
      B([["Прототип: ", { bold: true }], "0 ₸ на вычисления — бесплатные видеокарты Kaggle и Colab (T4, около 2 GPU-часов на " +
        "обучение); открытые модели XLM-R, NLLB, Whisper, NVIDIA FastConformer, ISSAI KazLLM; код и корпус открыты."]),
      B([["Пилот (оценка): ", { bold: true }], "один GPU-сервер (T4/L4) для распознавания и модели — порядка $400–600 в месяц в " +
        "облаке; вычитка казахского фразобанка носителем — около 40 часов; интеграция с антифродом — силами банка-партнёра."]),
    ]],
    ["10. Риски и меры", [
      ...table(["Риск", "Мера"], [
        ["Синтетика не равна живой речи", "Внешний тест на реальных звонках; пилот на обезличенных звонках банка"],
        ["Порог не переносится на реальные звонки", "Калибровка на данных каждого банка — часть федеративного протокола"],
        ["Ошибки распознавания на телефонном звуке", "Двуязычная модель kk+ru; модели ISSAI; обучение на тексте с ошибками распознавания"],
        ["Момент тревоги зависит от нарезки реплик", "Разделение говорящих (диаризация); обучение на так же нарезанных репликах"],
        ["Приватность и закон о персональных данных", "Анализ на стороне банка или устройства, согласие клиента, обмен только весами"],
        ["Мошенники меняют сценарии", "Федеративное дообучение; таксономия обновляется по сводкам ведомств"],
        ["Клонированный голос по тексту не отличить", "Акустический модуль — следующий этап"],
      ], [2.6, 4.4], { boldFirst: true, left: true, keep: true }),
    ]],
    ["11. Команда", [
      B([["Dauren Oralbek ", { bold: true }], "— машинное обучение, данные, разработка (4 курс, Statistics and Data Science, SDU University)."]),
      B([["Научный руководитель: ", { bold: true }], "Kuralay Apseit, координатор программы (преподаватель), SDU University."]),
      B([["Нужно для пилота: ", { bold: true }], "банк-партнёр с обезличенными звонками колл-центра, эксперт антифрода, " +
        "наставник; ISSAI (партнёр конкурса) — казахское распознавание речи."]),
    ]],
    ["12. Материалы заявки (п. 8 Положения)", [
      ...table(["Материал", "Файл", "Статус"], [
        ["Резюме на русском и английском (≤ 1 стр.)", "Qalqan_one-pager_RU.docx, Qalqan_one-pager_EN.docx", "готово"],
        ["Pitch-deck (10–12 слайдов)", "Qalqan_pitch-deck.pptx — 12 слайдов", "готово"],
        ["Техническое приложение", "Qalqan_tech-appendix.docx — методика, данные, метрики, тест-кейсы, TRL", "готово"],
        ["Демо", "Streamlit-приложение: разговор по репликам и живой звонок; локально или в Google Colab", "готово"],
        ["Видео до 5 минут", "сценарий: video_script.md", "[запись]"],
        ["Исходный код и корпус", "github.com/daurenoralbek/qalqan", "готово"],
        ["Заявка от ОВПО", "оформляет университет", "—"],
      ], [2.3, 3.7, 1.0], { left: true, keep: true }),
    ]],
    ["13. Соответствие критериям оценки (п. 7 Положения)", [
      ...table(["Критерий", "Где показано"], [
        ["Актуальность идеи", "Разд. 2 — статистика Антифрод-центра НБ РК, схемы 2026 года"],
        ["Техническая значимость", "Разд. 4–5 — инкрементальная детекция на казахском и русском, федеративное обучение"],
        ["Степень готовности", "TRL 4, работающее демо с живым звонком, разд. 6"],
        ["Результаты и эффекты", "Разд. 6 — проверка на реальных звонках, сравнение с правилами"],
        ["Возможность интеграции / масштабирования", "Разд. 7"],
        ["План реализации", "Разд. 8 — от прототипа до сети банков"],
        ["Стоимость разработки", "Разд. 9"],
        ["Новизна и оригинальность", "Разд. 5"],
        ["Укомплектованность команды", "Разд. 11"],
      ], [2.4, 4.6], { boldFirst: true, left: true, keep: true }),
    ]],
  ],
};

const EN = {
  file: "Qalqan_proposal_EN.docx",
  docTitle: "Qalqan — project proposal",
  kicker: "Project proposal",
  subtitle: "A detector that warns during the phone call — before the person reads out the code. " +
    "Kazakh, Russian and code-switched speech.",
  footer: "Qalqan — project proposal · page ",
  info: [
    ["Competition", "2nd National Student Competition of Projects and Research (Association of Banks of Kazakhstan, State Credit Bureau, KBTU, NU), 2026"],
    ["Track", "AI for Finance — anti-fraud; countering online fraud"],
    ["Project type (Regulation, §7)", "MVP / prototype with a demo"],
    ["Author", "Dauren Oralbek, 4th year, Statistics and Data Science, SDU University"],
    ["Supervisor", "Kuralay Apseit, Program Coordinator (Lecturer), SDU University"],
    ["Readiness", "TRL 4 — prototype validated on a synthetic corpus and on real public call recordings"],
    ["Code and demo", "github.com/daurenoralbek/qalqan · demo app (local or Google Colab) · video: [link]"],
  ],
  sections: [
    ["1. Summary", [
      P(["Phone scams account for 22% of the 80,871 fraud-related incidents recorded by the Anti-Fraud Centre of the " +
        "National Bank of Kazakhstan. Today an incident is handled after the person has already read out a code or " +
        "transferred money. ", ["Qalqan", { bold: true }], " listens to the conversation, transcribes it and after every " +
        "turn re-estimates the risk from everything said so far. The goal is to warn at the pressure stage — before the " +
        "request for a code, a transfer or a remote-access app. The prototype handles Kazakh, Russian and code-switched " +
        "speech: on a held-out test the alert comes before the target action in 85% of cases (keyword rules: 36%); on real " +
        "calls ROC AUC is 0.67–0.91 versus 0.50 for the rules."]),
    ]],
    ["2. Problem and relevance", [
      B([["Scale. ", { bold: true }], "National Bank Anti-Fraud Centre (as of 1 Jan 2026): 80,871 fraud-related incidents, " +
        "22% phone scams, 19% fake investments. ₸2.8 bn blocked and over ₸500 m returned to victims — all after the fact."]),
      B([["Reactive process. ", { bold: true }], "Money leaves within minutes of a call; the bank sees the transaction but " +
        "not the conversation that led the person to it."]),
      B([["Scripts change monthly. ", { bold: true }], "2026: SMS bombing + “Antispam”, fake couriers asking for a code, " +
        "the “medical declaration number”, money-mule recruitment, voice cloning. Keyword rules cannot keep up: in our test " +
        "they missed all 4 real scam calls to Kazakhstani residents."]),
      B([["Kazakh language. ", { bold: true }], "There are no tools or open data for fraud detection in Kazakh and " +
        "code-switched speech; elderly and Kazakh-speaking clients are the most exposed."]),
    ]],
    ["3. Goal and objectives", [
      P([["Goal: ", { bold: true }], "a system that warns the client about fraud during the call, before they take the " +
        "action that loses the money."]),
      P("Objectives — all met at prototype level:", { after: 40 }),
      B("a taxonomy of schemes built from official 2026 warnings by Kazakhstani authorities (National Bank, Prosecutor General, Interior Ministry, pension fund, Health Ministry, Financial Monitoring Agency);"),
      B("an open synthetic dialogue corpus without personal data — Kazakh, Russian, code-switched;"),
      B("an incremental detector that scores the risk after every turn;"),
      B("validation on real calls and comparison with keyword rules;"),
      B("federated learning: banks train a shared model without exchanging call recordings;"),
      B("a live-call demo: microphone → speech recognition → risk in real time."),
    ]],
    ["4. Solution", [
      P([["How it works: ", { bold: true }], "call → speech recognition (bilingual NVIDIA FastConformer, Kazakh + Russian) → " +
        "XLM-RoBERTa + LoRA estimates the fraud probability from everything said → an accumulator smooths the risk → " +
        "above the threshold, a warning with a plain-language reason."]),
      B([["Early warning. ", { bold: true }], "The metric is not “is the whole call a scam” but “did the alert come before " +
        "the request for a code or a transfer”."]),
      B([["No speaker roles. ", { bold: true }], "The model does not need to know who is speaking: it works on raw speech " +
        "recognition, one microphone for both voices."]),
      B([["Explainability. ", { bold: true }], "Next to the risk — a reason: “you are told not to hang up”, “you are asked " +
        "for an SMS code” (23 red flags in the taxonomy)."]),
      B([["No personal data. ", { bold: true }], "22 scenarios in 11 topics (a scam and a legitimate call on the same topic), " +
        "2,501 phrasings in Russian and Kazakh."]),
      B([["Privacy. ", { bold: true }], "Analysis on the bank’s side or on the device; in federated learning only LoRA " +
        "weights leave the bank — 5.9 MB per round."]),
    ]],
    ["5. Novelty", [
      B("To our knowledge, the first conversational fraud detector in Kazakhstan with early warning in Kazakh and code-switched speech."),
      B("An open corpus and the “alert before the target action” metric instead of whole-call classification."),
      B("A method for finding artefacts in synthetic data: three were found and removed (call topic, reused phrasings, " +
        "politeness), each is now checked automatically. Fixing the last one lowered the score on our own test " +
        "(0.85 → 0.81) and raised it on real calls — an honesty check."),
      B("A LoRA-based federated scheme for Kazakhstani banks: 0.5% of parameters trained, weights exchanged instead of recordings."),
    ]],
    ["6. Results (TRL 4)", [
      P("ROC AUC on real calls and the held-out test figures are means over three training runs; the model never saw the " +
        "real calls, neither in training nor when choosing the threshold. The federated experiment is on the held-out synthetic test.", { after: 60, keepNext: true }),
      ...table(["Metric", "Qalqan", "Comparison"], [
        ["Real vishing (Korean FSS → ru), ROC AUC", "0.799", "rules 0.505"],
        ["Real scam calls vs calls to a bank, ROC AUC", "0.910", "rules 0.505"],
        ["Scam vs a legitimate call on the same topic (hardest), ROC AUC", "0.670", "rules 0.505"],
        ["The same calls translated to Kazakh (ISSAI KazLLM), ROC AUC", "0.789", "rules 0.512"],
        ["Held-out test: alert before the request for a code / transfer", "85%", "rules 36%"],
        ["False alarms at the rules’ recall", "0.1%", "rules 43%"],
        ["Federated learning (banks saw different schemes), ROC AUC", "FedAvg 0.756", "alone 0.59–0.71; all data pooled 0.824"],
        ["Kazakh speech recognition (FLEURS), word error rate", "10.9%; phone channel 11.8%", "Whisper small 72.7%"],
        ["Live call: from end of phrase to risk on screen", "1.1 s (laptop); 0.85 s (GPU)", "—"],
      ], [3.4, 1.5, 1.9]),
      P([["Weak spots, stated plainly: ", { bold: true }], "a legitimate call on the same topic is the hardest to tell apart " +
        "(0.67); the threshold must be calibrated on the bank’s data; on real calls the moment of the alert depends strongly on " +
        "where the turns are cut — speaker diarisation is needed. No real Kazakh-language scam recordings are publicly available."]),
    ]],
    ["7. Integration and scaling", [
      B([["Integration points: ", { bold: true }], "the bank’s anti-fraud system (incoming calls to clients’ numbers, with " +
        "consent), a telecom operator, the bank’s mobile app."]),
      B([["Load: ", { bold: true }], "on a T4 GPU a 4-second turn is transcribed in 0.03 s and the risk is updated in 15–17 ms; " +
        "the prototype already runs on a cloud GPU with the browser streaming the audio. Server capacity (how many calls in " +
        "parallel) is to be measured in the pilot."]),
      B([["Bank network: ", { bold: true }], "federation through the Association of Banks / National Bank Anti-Fraud Centre — " +
        "a shared model without exchanging recordings; new schemes enter the model through fine-tuning at the bank that met them."]),
    ]],
    ["8. Implementation plan", [
      ...table(["Stage", "When", "Outcome"], [
        ["SDU internal selection", "by 1 October 2026", "Defence before the university committee"],
        ["Submission to the Organising Committee", "by 20 October 2026", "Materials per §8 of the Regulation, demo video"],
        ["Final", "10 November 2026, KBTU", "5–7 minute pitch and Q&A"],
        ["TRL 5", "Q4 2026 – Q1 2027", "Pilot with a bank on anonymised call-centre calls; threshold calibration; native-speaker review of the Kazakh text"],
        ["TRL 6", "Q2 2027", "Streaming kk/ru speech recognition (ISSAI models), speaker diarisation, API for anti-fraud"],
        ["TRL 7", "H2 2027", "Pilot with clients via the bank app or the operator network, with client consent"],
        ["Network", "2028", "Federation of banks through the Association of Banks / National Bank Anti-Fraud Centre"],
      ], [1.6, 1.6, 3.8], { boldFirst: true, left: true }),
    ]],
    ["9. Cost and resources", [
      B([["Prototype: ", { bold: true }], "₸0 for compute — free Kaggle and Colab GPUs (T4, about 2 GPU-hours of training); " +
        "open models XLM-R, NLLB, Whisper, NVIDIA FastConformer, ISSAI KazLLM; code and corpus are open."]),
      B([["Pilot (estimate): ", { bold: true }], "one GPU server (T4/L4) for speech recognition and the model — about " +
        "$400–600 per month in the cloud; native-speaker review of the Kazakh phrase bank — about 40 hours; anti-fraud " +
        "integration — by the partner bank."]),
    ]],
    ["10. Risks and mitigation", [
      ...table(["Risk", "Mitigation"], [
        ["Synthetic data is not live speech", "External test on real calls; pilot on anonymised bank calls"],
        ["The threshold does not transfer to real calls", "Per-bank calibration as part of the federated protocol"],
        ["Recognition errors on phone audio", "Bilingual kk+ru model; ISSAI models; training on text with recognition errors"],
        ["Alert timing depends on how turns are cut", "Speaker diarisation; training on turns cut the same way"],
        ["Privacy and personal-data law", "Analysis on the bank’s side or device, client consent, only weights exchanged"],
        ["Scammers change scripts", "Federated fine-tuning; the taxonomy follows authorities’ warnings"],
        ["A cloned voice is indistinguishable in text", "Acoustic module — next stage"],
      ], [2.6, 4.4], { boldFirst: true, left: true, keep: true }),
    ]],
    ["11. Team", [
      B([["Dauren Oralbek ", { bold: true }], "— machine learning, data, development (4th year, Statistics and Data Science, SDU University)."]),
      B([["Supervisor: ", { bold: true }], "Kuralay Apseit, Program Coordinator (Lecturer), SDU University."]),
      B([["Needed for the pilot: ", { bold: true }], "a partner bank with anonymised call-centre calls, an anti-fraud expert, " +
        "a mentor; ISSAI (competition partner) — Kazakh speech recognition."]),
    ]],
    ["12. Submission materials (Regulation, §8)", [
      ...table(["Material", "File", "Status"], [
        ["Summary in Russian and English (≤ 1 page)", "Qalqan_one-pager_RU.docx, Qalqan_one-pager_EN.docx", "ready"],
        ["Pitch deck (10–12 slides)", "Qalqan_pitch-deck.pptx — 12 slides", "ready"],
        ["Technical appendix", "Qalqan_tech-appendix.docx — method, data, metrics, test cases, TRL", "ready"],
        ["Demo", "Streamlit app: turn-by-turn dialogue and live call; local or Google Colab", "ready"],
        ["Video up to 5 minutes", "script: video_script.md", "[recording]"],
        ["Source code and corpus", "github.com/daurenoralbek/qalqan", "ready"],
        ["Application from the university", "issued by the university", "—"],
      ], [2.3, 3.7, 1.0], { left: true, keep: true }),
    ]],
    ["13. Mapping to the evaluation criteria (Regulation, §7)", [
      ...table(["Criterion", "Where it is shown"], [
        ["Relevance of the idea", "§2 — National Bank Anti-Fraud Centre statistics, 2026 schemes"],
        ["Technical significance", "§4–5 — incremental detection in Kazakh and Russian, federated learning"],
        ["Readiness", "TRL 4, a working demo with a live call, §6"],
        ["Results and effects", "§6 — validation on real calls, comparison with rules"],
        ["Integration / scaling potential", "§7"],
        ["Implementation plan", "§8 — from prototype to a network of banks"],
        ["Development cost", "§9"],
        ["Novelty and originality", "§5"],
        ["Team completeness", "§11"],
      ], [2.4, 4.6], { boldFirst: true, left: true, keep: true }),
    ]],
  ],
};

function build(L) {
  const c = [];
  c.push(new Paragraph({ spacing: { after: 40 }, children: [r("Қалқан", { size: 52, bold: true, color: BLUE })] }));
  c.push(P([[L.kicker, { size: 30, bold: true }]], { after: 60 }));
  c.push(P([[L.subtitle, { size: 23, color: INK2 }]], { after: 140 }));
  c.push(...table(null, L.info, [1.7, 5.3], { boldFirst: true, left: true }));
  for (const [h, body] of L.sections) {
    c.push(H1(h));
    c.push(...body);
  }
  return new Document({
    creator: "Qalqan", title: L.docTitle,
    styles: { default: { document: { run: { font: FONT, size: 21 } } } },
    numbering: { config: [{ reference: "b", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
      alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 240 } } } }] }] },
    sections: [{
      properties: { page: { size: { width: PAGE_W, height: 16838 },
        margin: { top: 1000, bottom: 1000, left: MARGIN, right: MARGIN } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
        children: [r(L.footer, { size: 16, color: INK2 }),
          new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 16, color: INK2 })] })] }) },
      children: c,
    }],
  });
}

(async () => {
  for (const L of [RU, EN]) {
    const out = path.join(OUT_DIR, L.file);
    fs.writeFileSync(out, await Packer.toBuffer(build(L)));
    console.log("written", out);
  }
})();
