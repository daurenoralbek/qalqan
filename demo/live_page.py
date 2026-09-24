"""Қалқан — страница «Живой звонок»: звук → текст → риск в реальном времени (см. live.py)."""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

import browser_mic as BM
import live as L
from common import D, DEVICE, MODEL_DIR, RULE_TH, load, redflags, risk_chart, score_last

ROOT = Path(__file__).resolve().parent.parent
LOGS = Path(__file__).parent / "live_logs"            # расшифровки — только локально (.gitignore)
AUDIO_DIRS = [Path(__file__).parent / "audio", ROOT / "data" / "external" / "raw" / "youtube_ru"]
LANGS = {"русский": "ru", "казахский": "kk", "авто — вдвое медленнее": None}
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".webm", ".aac")
SILENT_DB = -85.0                                      # ниже — микрофон фактически молчит
GPU = DEVICE == "cuda"
GPU_NAME = torch.cuda.get_device_name(0) if GPU else ""
# приложение запущено не на этом компьютере (Colab): микрофона у сервера нет, звук — из браузера
REMOTE = "QALQAN_AUDIO_WS" in os.environ
SRC_LOCAL, SRC_BROWSER, SRC_FILE = "Микрофон этого компьютера", "Микрофон в браузере", "Аудиофайл (как по линии)"


@st.cache_resource(show_spinner="Загружаю распознавание речи (первый раз — до минуты)…")
def load_asr(name):
    asr = L.make_asr(ENGINES[name], threads=4)
    asr(np.zeros(L.SR, np.float32), "ru", None)        # прогрев: иначе первая реплика ждёт инициализации (на GPU ~1 с)
    return asr


@st.cache_resource(show_spinner=False)
def audio_hub():
    """Приёмник звука из браузера — один на процесс (browser_mic.py)."""
    return BM.Hub()


@st.cache_data(ttl=120, show_spinner=False)
def mics():
    try:
        return L.list_mics()
    except Exception:                                  # noqa: BLE001
        return []


ENGINES = {}                                           # подпись в интерфейсе → имя движка


def cached_engines():
    """Только модели, уже лежащие в кэше: ничего не скачиваем без спроса.
    На сервере с GPU (Colab) — все: там они скачиваются на стороне сервера и успевают
    в реальном времени (время — реплика 4 с на T4, kaggle/asr_gpu_bench.py)."""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    kk_turbo = ROOT / "models" / "asr" / "kazakh-turbo-ct2"
    if GPU:
        ENGINES.clear()
        ENGINES.update({"NVIDIA kk+ru — 0,03 с, двуязычная": "nemo",
                        "Whisper large-v3-turbo — 0,33 с, точнее на русском": "large-v3-turbo",
                        "Whisper large-v3 — 0,57 с": "large-v3",
                        "Whisper small — 0,13 с, слаба на казахском": "small"})
        if kk_turbo.exists():
            ENGINES["Казахская Whisper turbo — 0,32 с"] = str(kk_turbo)
        return list(ENGINES)
    known = [("models--OpenVoiceOS--stt_kk_ru_fastconformer_hybrid_large_onnx",
              "nemo", "NVIDIA kk+ru — быстрая, двуязычная"),
             ("models--Systran--faster-whisper-small", "small", "Whisper small"),
             ("models--Systran--faster-whisper-medium", "medium", "Whisper medium"),
             ("models--mobiuslabsgmbh--faster-whisper-large-v3-turbo", "large-v3-turbo",
              "Whisper large-v3-turbo — точная, но медленная на CPU"),
             ("models--Systran--faster-whisper-large-v3", "large-v3",
              "Whisper large-v3 — самая точная, для CPU слишком медленная")]
    ENGINES.clear()
    for d, engine, label in known:
        if (hub / d).exists():
            ENGINES[label] = engine
    if kk_turbo.exists():                              # локальная, вне git
        ENGINES["Казахская Whisper turbo — точная, но 22 с на фразу"] = str(kk_turbo)
    if not ENGINES:
        ENGINES["Whisper small"] = "small"
    return list(ENGINES)


def audio_files():
    return [p for d in AUDIO_DIRS if d.exists() for p in sorted(d.iterdir()) if p.suffix.lower() in AUDIO_EXTS]


def start_session(source, asr_name, language, min_silence_ms):
    ss = st.session_state
    if ss.get("live"):
        ss.live.stop()
    model, enc, meta = load()
    acc = meta["accumulator"]
    LOGS.mkdir(exist_ok=True)
    ss.live = L.LiveSession(
        source, load_asr(asr_name),
        score_fn=lambda turns: score_last(model, enc, turns),
        accumulate=lambda p: D.accumulate(p, acc["mode"], acc["a"]),
        rules=redflags.RuleBaseline(threshold=RULE_TH), language=language,
        segmenter=L.Segmenter(min_silence_ms=min_silence_ms),
        log_path=LOGS / time.strftime("live_%Y%m%d_%H%M%S.jsonl")).start()
    ss.live_source = source


def fmt_t(s):
    return f"{int(s // 60):02d}:{int(s % 60):02d}"


# ─────────────────────────────────────────────────────────────────────────
ss = st.session_state
model, enc, meta = load()
acc = meta["accumulator"]

with st.sidebar:
    st.header("Живой звонок")
    kinds = [SRC_BROWSER, SRC_FILE] if REMOTE else [SRC_LOCAL, SRC_BROWSER, SRC_FILE]
    kind = st.radio("Источник звука", kinds,
                    help="Телефон на громкой связи рядом с компьютером. «Микрофон в браузере» — звук "
                         "берёт браузер и передаёт туда, где запущено приложение (нужно, если оно "
                         "работает в облаке, напр. в Colab). Аудиофайл проигрывается с реальной "
                         "скоростью — как будто звонок идёт сейчас.")
    source = None
    if kind == SRC_BROWSER:
        hub = audio_hub()
        if hub.error:
            st.error(f"Приёмник звука не запустился: {hub.error}")
        else:
            # виджет стоит сразу под переключателем: его место на странице не меняется,
            # и при перезапуске скрипта (кнопка «Старт») браузер не перезагружает его
            st.iframe(BM.widget_html(), height=68)
            source = BM.BrowserMicSource(hub)
    elif kind == SRC_LOCAL:
        devs = mics()
        if devs:
            dev = st.selectbox("Микрофон", devs)
            source = L.MicSource(dev)
        else:
            st.error("Микрофоны не найдены — выберите «Микрофон в браузере».")
    else:
        up = st.file_uploader("Загрузить запись", type=[e[1:] for e in AUDIO_EXTS],
                              help="Запись звонка или голосовое сообщение. Файл сохраняется в "
                                   f"{AUDIO_DIRS[0].relative_to(ROOT)} на машине, где запущено приложение.")
        chosen = None
        if up is not None:
            AUDIO_DIRS[0].mkdir(exist_ok=True)
            chosen = AUDIO_DIRS[0] / Path(up.name).name
            if not chosen.exists() or chosen.stat().st_size != up.size:
                chosen.write_bytes(up.getvalue())
        files = audio_files()
        if files:
            f = st.selectbox("Файл", files, format_func=lambda p: p.name,
                             index=files.index(chosen) if chosen in files else 0,
                             help=f"Файлы из {AUDIO_DIRS[0].relative_to(ROOT)} (свои записи) "
                                  "и из внешнего теста, если он скачан.")
            start_s = st.number_input("Начать с секунды", 0, 3600, 0, 5)
            source = ("file", f, start_s)
        else:
            st.info("Загрузите запись выше.")
    asr_name = st.selectbox("Распознавание речи", cached_engines(),
                            help=("Время — на реплику 4 с на видеокарте. NVIDIA kk+ru обучена сразу на "
                                  "казахском и русском, язык выбирать не нужно; на телефонном звуке она "
                                  "лучшая для казахского. Whisper large-v3/turbo вдвое реже ошибаются на "
                                  "русском. Первый выбор модели — загрузка до пары минут.") if GPU else
                                 ("NVIDIA kk+ru обучена сразу на казахском и русском, язык выбирать не нужно "
                                  "и работает быстрее всех (~0,4 с на фразу). Модели Whisper на этом "
                                  "процессоре тратят от 2 с (small) до 20 с (large-v3) на фразу."))
    is_whisper = ENGINES.get(asr_name, "small") != "nemo"
    lang = LANGS[st.selectbox("Язык разговора", list(LANGS), disabled=not is_whisper,
                              help="Только для Whisper: автоопределение прогоняет распознавание дважды. "
                                   "Двуязычной модели язык указывать не нужно.")] if is_whisper else None
    min_sil = st.slider("Пауза, после которой реплика закончилась, мс", 300, 1200, 400, 50,
                        help="Меньше — быстрее тревога, но фразы чаще рвутся на части.")

    c1, c2 = st.columns(2)
    running = bool(ss.get("live")) and ss.live.running
    if c1.button("▶ Старт", disabled=source is None, type="primary", width="stretch"):
        if isinstance(source, tuple):
            with st.spinner("Читаю файл…"):
                source = L.FileSource(source[1], start_s=source[2])
        start_session(source, asr_name, lang, min_sil)
        st.rerun()
    if c2.button("■ Стоп", disabled=not running, width="stretch"):
        ss.live.stop()
        st.rerun()

    st.divider()
    th = st.slider("Порог тревоги модели", 0.30, 0.99, float(round(acc["threshold"], 2)), 0.01,
                   help="По умолчанию — порог, выбранный на валидации (FPR ≤ 5%).")
    show_rules = st.checkbox("Показывать правила (красные флаги)", value=True)
    where = f"видеокарта {GPU_NAME}" if GPU else "процессор"
    st.caption(f"Модель: {MODEL_DIR.name} · распознавание: {asr_name} · вычисления: {where}. "
               "Звук не сохраняется; расшифровка пишется только в demo/live_logs "
               "на машине, где запущено приложение.")

st.title("🎙️ Живой звонок")
st.markdown("Телефон на **громкой связи** рядом с компьютером — Қалқан слушает разговор, распознаёт речь "
            "и после каждой фразы пересчитывает риск. Кто говорит, модели знать не нужно.")


@st.fragment(run_every=1.0)
def live_panel():
    s = ss.get("live")
    if not s:
        st.info("Выберите источник звука слева и нажмите «▶ Старт». Для проверки без звонка — "
                "«Аудиофайл»: запись проиграется с реальной скоростью, как будто звонок идёт сейчас.")
        return
    snap = s.snapshot()
    turns = snap["turns"]

    # ── состояние ──
    if snap["error"]:
        st.error(f"Ошибка: {snap['error']}")
    st_line = f"**{snap['status']}** · {fmt_t(snap['elapsed'])}"
    if s.running:
        st_line += " · 🗣️ идёт речь" if snap["in_speech"] else " · тишина"
        if snap["busy"] or snap["backlog"]:
            st_line += f" · распознаю (в очереди {snap['backlog']})"
        st_line += f" · уровень {snap['level_db']:.0f} дБ"
    st.markdown(st_line)
    src, hs = ss.get("live_source"), None
    if isinstance(src, BM.BrowserMicSource) and s.running:
        hs = src.hub.status()
        if not hs["connected"]:
            st.warning("Браузер не передаёт звук: нажмите слева «🎙 Включить микрофон» и разрешите "
                       "доступ к микрофону.")
        elif hs["rtt_s"] is not None:
            st.caption(f"Звук идёт из браузера · микрофон {hs['rate']} Гц · сеть туда-обратно "
                       f"{hs['rtt_s'] * 1000:.0f} мс (задержка ниже считается от прихода звука на сервер)")
    if (s.running and isinstance(src, (L.MicSource, BM.BrowserMicSource)) and snap["elapsed"] > 4
            and snap["level_db"] < SILENT_DB):
        if isinstance(src, BM.BrowserMicSource):
            if hs and hs["connected"]:
                st.warning("Микрофон браузера отдаёт тишину. Проверьте, какой микрофон выбран "
                           "(значок микрофона в адресной строке) и что он не выключен.")
        else:
            st.warning("Микрофон отдаёт тишину. Проверьте, что он не выключен, и что Windows разрешает "
                       "доступ: Параметры → Конфиденциальность и защита → Микрофон → «Разрешить классическим "
                       "приложениям доступ к микрофону».")

    if not turns:
        st.caption("Реплики появятся здесь после первой паузы в речи.")
        return

    model_r = [t.risk for t in turns]
    rules_r = [t.rules for t in turns]
    alert = D.first_alert(model_r, th)
    r_alert = D.first_alert(rules_r, RULE_TH)

    left, right = st.columns([1.05, 1], gap="large")
    with right:
        if alert >= 0:
            st.error(f"**Высокий риск мошенничества** — с {fmt_t(turns[alert].end_s)} разговора "
                     f"(реплика {alert + 1}). Прервите разговор и перезвоните в организацию по "
                     "официальному номеру. Никому не называйте коды из SMS.", icon="🚨")
        elif model_r[-1] >= 0.8 * th:
            st.warning("**Внимание:** разговор похож на мошеннический, но уверенности пока нет.", icon="⚠️")
        else:
            st.success("**Признаков мошенничества не видно.**", icon="✅")
        st.altair_chart(risk_chart([{"text": t.text} for t in turns], model_r, rules_r, th, None,
                                   show_rules, height=280), width="stretch")
        lat = L.latency_summary(turns)
        c1, c2, c3 = st.columns(3)
        c1.metric("Риск сейчас", f"{model_r[-1]:.0%}")
        c2.metric("Задержка, медиана", f"{lat['median_s']:.1f} с",
                  help="От конца фразы до риска на экране: пауза + распознавание + детектор.")
        c3.metric("Правила", "тревога" if r_alert >= 0 else "молчат")
        st.caption(f"Из чего складывается задержка (медиана): пауза {lat['endpoint_s']:.1f} с · "
                   f"распознавание {lat['asr_s']:.1f} с · детектор {lat['score_s'] * 1000:.0f} мс · "
                   f"90% реплик — не дольше {lat['p90_s']:.1f} с.")

    with left:
        st.subheader("Разговор")
        for i, t in enumerate(turns):
            with st.chat_message("speech", avatar="🎧"):
                st.markdown(t.text)
                note = (f"{fmt_t(t.start_s)} · {t.lang} · риск **{t.risk:.0%}** · "
                        f"на экране через {t.latency_s:.1f} с")
                if t.flags:
                    note += " · флаги: " + "; ".join(t.flags)
                st.caption(f"{i + 1}. {note}")

    if not s.running:
        with st.expander("Таблица задержек"):
            st.dataframe(pd.DataFrame([{
                "Реплика": t.idx + 1, "Начало": fmt_t(t.start_s), "Длина, с": round(t.end_s - t.start_s, 1),
                "Пауза, с": round(t.endpoint_wait_s, 2), "Очередь, с": round(t.queue_s, 2),
                "Распознавание, с": round(t.asr_s, 2), "Детектор, с": round(t.score_s, 3),
                "Итого, с": round(t.latency_s, 2), "Риск": f"{t.risk:.0%}", "Текст": t.text}
                for t in turns]), hide_index=True, width="stretch")


live_panel()
