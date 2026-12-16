"""
Қалқан — детектор красных флагов на уровне реплики.

Служит двум целям:
  1. Аннотация корпуса: какие флаги фактически присутствуют в тексте реплики
     (метка выводится из самого текста, а не приписывается по ярлыку сценария).
  2. Rule-based бейзлайн, который должна превзойти обученная модель.

Паттерны покрывают русский и казахский.
"""

import re
from typing import Dict, List

# ─────────────────────────────────────────────────────────────────────────
# Паттерны красных флагов. Ключи совпадают с red_flag_catalog в таксономии.
# ─────────────────────────────────────────────────────────────────────────

PATTERNS: Dict[str, List[str]] = {
    "sms_code_request": [
        r"продиктуйте\s+код", r"назовите\s+код", r"код\s+из\s+(смс|sms|сообщени)",
        r"(четыре|4)\s+цифр\w*\s+из\s+(смс|sms|сообщени)", r"код\s+подтверждени\w*\s+(из|с)\s+",
        r"скажите\s+код", r"диктуйте\s+код",
        r"кодты\s+айты\w*", r"sms-т[еі]\w*\s+код\w*\s+айты", r"растау\s+код\w*\s+айты",
        r"хабарламадағы\s+(төрт|4)\s+сан",
    ],
    "safe_account": [
        r"безопасн\w*\s+счёт", r"безопасн\w*\s+счет", r"резервн\w*\s+счёт", r"резервн\w*\s+счет",
        r"специальн\w*\s+счёт", r"страхов\w*\s+счёт",
        r"қауіпсіз\s+шот", r"резервтік\s+шот",
    ],
    "remote_access_request": [
        r"anydesk", r"teamviewer", r"rustdesk", r"quicksupport",
        r"установите\s+(приложени|программ)\w*\s+(для\s+)?(удал[её]нн|поддержк)",
        r"программ\w*\s+удал[её]нн\w*\s+доступ",
        r"қашықтан\s+қолдау\s+қосымша", r"қосымшасын\s+орнаты",
    ],
    "screen_share_request": [
        r"демонстраци\w*\s+экран", r"покажите\s+экран", r"включите\s+показ\s+экран",
        r"экранды\s+көрсету",
    ],
    "keep_line_open": [
        r"не\s+кладите\s+трубку", r"не\s+вешайте\s+трубку", r"лини\w*\s+должна\s+оставаться",
        r"оставайтесь\s+на\s+линии", r"не\s+прерывайте\s+(разговор|звонок)",
        r"телефонды\s+қоймаңыз", r"желі\s+ашық\s+тұруы",
    ],
    "secrecy_demand": [
        # намеренно широкие: та же лексика встречается и в легитимной речи
        # («не говори маме, готовлю сюрприз») — модель обязана различать по контексту
        r"никому\s+не\s+(сообщ|говор|рассказ)\w*",
        r"не\s+(говори|говорите|рассказывай|рассказывайте)\w*\s+(пока\s+)?(никому|маме|папе|жене|мужу|родным)",
        r"(маме|папе|жене|мужу|родным)\s+(пока\s+)?не\s+говори\w*",
        r"это\s+конфиденциальн\w*\s+информаци\w*,?\s+не",
        r"не\s+звони\w*\s+никому",
        r"ешкімге\s+айтпа", r"анама\s+айтпа", r"әзірше\s+айтпа",
    ],
    "actor_handoff": [
        r"соединяю\s+вас\s+с", r"сейчас\s+с\s+вами\s+будет\s+говорить",
        r"перевожу\s+на\s+(следовател|специалист|сотрудник)",
        r"это\s+(старший\s+)?лейтенант", r"тергеуші(мен)?\s+байланыстыр",
    ],
    "guaranteed_returns": [
        r"доход\w*\s+гарантирован", r"гарантированн\w*\s+(доход|прибыл)",
        r"риска?\s+(практически\s+)?нет", r"без\s+риска",
        r"кіріс\w*\s+кепілдендірілген", r"тәуекел\s+жоқ",
    ],
    "unrequested_loan": [
        r"на\s+ва(ше|с)\s+имя\s+(пытаются\s+)?оформ\w*\s+кредит",
        r"подана\s+заявка\s+на\s+кредит", r"оформляют\s+кредит",
        r"заявк\w*\s+на\s+кредит\s+одобрен",
        r"атыңызға\s+несие", r"несиеге\s+өтінім",
    ],
    "time_pressure": [
        r"у\s+(вас|нас)\s+(осталось\s+)?(две|пять|десять|\d+)\s+минут",
        r"сейчас\s+заблокиру\w*", r"успеть\s+(сейчас|до)", r"иначе\s+будет\s+поздно",
        r"в\s+течение\s+суток", r"до\s+конца\s+(рабочего\s+дня|квартала)",
        r"мест\s+осталось", r"набор\s+закрыва\w*",
        r"уақыт\s+бар", r"үлгеру\s+керек", r"орын\s+аз\s+қалды",
    ],
    "credential_harvesting": [
        r"(введите|укажите|назовите|продиктуйте)\s+(номер\s+)?(удостоверени|иин|карт)",
        r"данные\s+карты", r"срок\s+действия\s+карты", r"cvv",
        r"жеке\s+куәлік\s+нөмір", r"карта\s+деректер",
    ],
    "unsolicited_link": [
        r"перейдите\s+по\s+ссылк", r"подтвердите[:\s]+http", r"проверьте[:\s]+http",
        r"сілтеме\s+арқылы", r"сілтемеге\s+өт",
    ],
    "no_callback_possible": [
        r"перезвонить\s+не\s+(смогу|могу)", r"телефон\s+(сейчас\s+)?(сядет|отключится|разряд)",
        r"не\s+перезванивайте", r"қайта\s+қоңырау\s+шала\s+алмаймын",
        r"телефон\s+өшеді",
    ],
    "emotional_urgency": [
        r"попал\s+в\s+авари", r"меня\s+задержали", r"нужны\s+деньги\s+срочно",
        r"прямо\s+сейчас,?\s+потом\s+объясню", r"тут\s+вс[её]\s+сложно",
        r"жол\s+апатына", r"ұстап\s+алды", r"қазір\s+аудар",
    ],
    "exit_fee_trap": [
        r"для\s+вывода\s+нужно", r"оплатить\s+налог", r"подтверждающ\w*\s+взнос",
        r"комисси\w*\s+для\s+вывода",
        r"шығару\s+үшін\s+.*төлеу", r"растау\s+жарнас",
    ],
    "scarcity_pressure": [
        r"мест\s+(осталось\s+)?немного", r"закрываем\s+сегодня",
        r"специальн\w*\s+ставк\w*\s+сейчас",
        r"акци\w*\s+(заканчива|действует\s+до)", r"услови\w*\s+.*действуют\s+до",
        r"орын\s+аз", r"акция\s+ай\s+соңында",
    ],
    "service_disconnection_threat": [
        r"номер\s+будет\s+отключ", r"доступ\s+будет\s+(закрыт|ограничен)",
        r"передан\s+другому\s+абонент",
        r"услуга\s+будет\s+(приостановлен|отключен)",
        r"(запись|заявк\w*)\s+.*автоматически\s+(снимет|аннулир)",
        r"нөмір\s+.*өшіріледі", r"қызмет\s+тоқтатылады",
    ],
    "device_lockout": [
        r"телефон\s+может\s+.*заблокир", r"не\s+перезагружайте\s+устройство",
        r"телефон\s+уақытша\s+бұғатта",
    ],
    "benefit_lure": [
        r"вам\s+положен\w*\s+(перерасч[её]т|доплат|выплат)", r"неучт[её]нн\w*\s+стаж",
        r"скидк\w*\s+\d+\s*%", r"действует\s+скидк",
        r"есепке\s+алынбаған\s+еңбек", r"жеңілдік",
    ],
    "manufactured_urgency": [
        r"атака\s+продолжается", r"массов\w*\s+(smsс|смс|sms)[-\s]?атак",
        r"попытка\s+взлома",
        r"жаппай\s+sms", r"шабуыл\s+жалғасуда",
    ],
}

COMPILED = {flag: [re.compile(p, re.IGNORECASE) for p in pats]
            for flag, pats in PATTERNS.items()}

# Веса из таксономии (red_flag_catalog)
WEIGHTS: Dict[str, float] = {
    "sms_code_request": 0.95, "safe_account": 0.95, "remote_access_request": 0.93,
    "screen_share_request": 0.90, "keep_line_open": 0.88, "secrecy_demand": 0.85,
    "actor_handoff": 0.80, "guaranteed_returns": 0.85, "unrequested_loan": 0.75,
    "time_pressure": 0.70, "credential_harvesting": 0.85, "unsolicited_link": 0.70,
    "no_callback_possible": 0.75, "emotional_urgency": 0.65, "exit_fee_trap": 0.80,
    "scarcity_pressure": 0.60, "service_disconnection_threat": 0.65,
    "device_lockout": 0.90, "benefit_lure": 0.55, "manufactured_urgency": 0.70,
}

EXPLAIN_RU: Dict[str, str] = {
    "sms_code_request": "Просят назвать код из SMS",
    "safe_account": "Предлагают перевести на «безопасный счёт»",
    "remote_access_request": "Просят установить программу удалённого доступа",
    "screen_share_request": "Просят включить демонстрацию экрана",
    "keep_line_open": "Требуют не класть трубку",
    "secrecy_demand": "Требуют никому не рассказывать",
    "actor_handoff": "Передают разговор «сотруднику органов»",
    "guaranteed_returns": "Обещают доход без риска",
    "unrequested_loan": "Речь о кредите, который вы не оформляли",
    "time_pressure": "Искусственный дефицит времени",
    "credential_harvesting": "Запрашивают данные карты или удостоверения",
    "unsolicited_link": "Присылают ссылку без вашего запроса",
    "no_callback_possible": "Утверждают, что перезвонить нельзя",
    "emotional_urgency": "Давят на эмоции и срочность",
    "exit_fee_trap": "Для вывода прибыли требуют доплату",
    "scarcity_pressure": "«Мест мало, решайте сейчас»",
    "service_disconnection_threat": "Угрожают отключить услугу",
    "device_lockout": "Предупреждают о блокировке устройства",
    "benefit_lure": "Обещают выплату или льготу",
    "manufactured_urgency": "Срочность создана самими звонящими",
}


def detect(text: str) -> List[str]:
    """Вернуть список красных флагов, найденных в реплике."""
    found = []
    for flag, regexes in COMPILED.items():
        if any(r.search(text) for r in regexes):
            found.append(flag)
    return found


def risk_from_flags(flags: List[str]) -> float:
    """
    Агрегировать флаги в риск через noisy-OR:
        1 - Π(1 - w_i)
    Несколько слабых флагов вместе дают больше, чем каждый по отдельности,
    но риск никогда не достигает единицы.
    """
    p = 1.0
    for f in flags:
        p *= (1.0 - WEIGHTS.get(f, 0.5))
    return round(1.0 - p, 4)


EXPLAIN_EN: Dict[str, str] = {
    "sms_code_request": "Asks for the code from an SMS",
    "safe_account": "Offers a transfer to a \"safe account\"",
    "remote_access_request": "Asks to install a remote-access app",
    "screen_share_request": "Asks you to share your screen",
    "keep_line_open": "Demands that you don't hang up",
    "secrecy_demand": "Demands that you tell no one",
    "actor_handoff": "Hands the call over to an \"officer\"",
    "guaranteed_returns": "Promises risk-free profit",
    "unrequested_loan": "Mentions a loan you did not take",
    "time_pressure": "Artificial time pressure",
    "credential_harvesting": "Asks for card or ID details",
    "unsolicited_link": "Sends a link you did not ask for",
    "no_callback_possible": "Claims you cannot call back",
    "emotional_urgency": "Emotional pressure and urgency",
    "exit_fee_trap": "Demands a fee to withdraw your profit",
    "scarcity_pressure": "\"Few places left, decide now\"",
    "service_disconnection_threat": "Threatens to cut off a service",
    "device_lockout": "Warns that your device will be blocked",
    "benefit_lure": "Promises a payment or benefit",
    "manufactured_urgency": "Urgency created by the callers themselves",
}


def explain(flags: List[str], lang: str = "en") -> List[str]:
    """Человекочитаемое объяснение для интерфейса."""
    table = EXPLAIN_EN if lang == "en" else EXPLAIN_RU
    return [table.get(f, f) for f in flags]


class RuleBaseline:
    """
    Бейзлайн: накопительный риск по красным флагам с порогом.
    Обученная модель обязана его превзойти — особенно по false positive rate
    на трудных негативах и по раннему срабатыванию.
    """

    def __init__(self, threshold: float = 0.8, decay: float = 0.9):
        self.threshold = threshold
        self.decay = decay

    def score_dialogue(self, turns: List[dict]) -> List[float]:
        """Вернуть накопительный риск после каждой реплики."""
        scores, running = [], 0.0
        for t in turns:
            flags = detect(t["text"])
            turn_risk = risk_from_flags(flags)
            running = max(turn_risk, running * self.decay)
            scores.append(round(running, 4))
        return scores

    def first_alert_index(self, turns: List[dict]) -> int:
        """Индекс первой реплики, где риск превысил порог. -1 если не сработал."""
        for i, s in enumerate(self.score_dialogue(turns)):
            if s >= self.threshold:
                return i
        return -1


if __name__ == "__main__":
    samples = [
        "Не кладите трубку, линия должна оставаться открытой.",
        "Переведите остаток на безопасный счёт, реквизиты сейчас продиктую.",
        "Зафиксирована операция на 250000 тенге. Вы её совершали?",
        "Можете положить трубку и перезвонить нам по номеру на обороте карты.",
        "Телефонды қоймаңыз, желі ашық тұруы керек.",
        "Позвони маме, она в курсе, я ей вчера говорил.",
    ]
    for s in samples:
        f = detect(s)
        print(f"{risk_from_flags(f):.2f}  {s[:60]:62s} {explain(f)}")
