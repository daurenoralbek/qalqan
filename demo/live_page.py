"""Qalqan — "Live call" page: audio → text → risk in real time (see live.py)."""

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
LOGS = Path(__file__).parent / "live_logs"            # transcripts stay local (.gitignore)
AUDIO_DIRS = [Path(__file__).parent / "audio", ROOT / "data" / "external" / "raw" / "youtube_ru"]
LANGS = {"Russian": "ru", "Kazakh": "kk", "auto-detect (twice as slow)": None}
AUDIO_EXTS = (".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".webm", ".aac")
SILENT_DB = -85.0                                      # below this the microphone is effectively silent
GPU = DEVICE == "cuda"
GPU_NAME = torch.cuda.get_device_name(0) if GPU else ""
# the app runs on another machine (Colab): the server has no microphone, audio comes from the browser
REMOTE = "QALQAN_AUDIO_WS" in os.environ
SRC_LOCAL, SRC_BROWSER, SRC_FILE = "This computer's microphone", "Browser microphone", "Audio file (played as a call)"


@st.cache_resource(show_spinner="Loading speech recognition (first time — up to a minute)…")
def load_asr(name):
    asr = L.make_asr(ENGINES[name], threads=4)
    asr(np.zeros(L.SR, np.float32), "ru", None)        # warm-up: otherwise the first turn waits (~1 s on GPU)
    return asr


@st.cache_resource(show_spinner=False)
def audio_hub():
    """Receiver of browser audio — one per process (browser_mic.py)."""
    return BM.Hub()


@st.cache_data(ttl=120, show_spinner=False)
def mics():
    try:
        return L.list_mics()
    except Exception:                                  # noqa: BLE001
        return []


ENGINES = {}                                           # label in the UI → engine name


def cached_engines():
    """Only models already in the cache: nothing is downloaded without asking.
    On a GPU server (Colab) — all of them: they download on the server side and run in
    real time (times are per 4 s turn on a T4, kaggle/asr_gpu_bench.py)."""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    kk_turbo = ROOT / "models" / "asr" / "kazakh-turbo-ct2"
    if GPU:
        ENGINES.clear()
        ENGINES.update({"NVIDIA kk+ru — 0.03 s, bilingual": "nemo",
                        "Whisper large-v3-turbo — 0.33 s, more accurate in Russian": "large-v3-turbo",
                        "Whisper large-v3 — 0.57 s": "large-v3",
                        "Whisper small — 0.13 s, weak in Kazakh": "small"})
        if kk_turbo.exists():
            ENGINES["Kazakh Whisper turbo — 0.32 s"] = str(kk_turbo)
        return list(ENGINES)
    known = [("models--OpenVoiceOS--stt_kk_ru_fastconformer_hybrid_large_onnx",
              "nemo", "NVIDIA kk+ru — fast, bilingual"),
             ("models--Systran--faster-whisper-small", "small", "Whisper small"),
             ("models--Systran--faster-whisper-medium", "medium", "Whisper medium"),
             ("models--mobiuslabsgmbh--faster-whisper-large-v3-turbo", "large-v3-turbo",
              "Whisper large-v3-turbo — accurate, but slow on CPU"),
             ("models--Systran--faster-whisper-large-v3", "large-v3",
              "Whisper large-v3 — most accurate, too slow for CPU")]
    ENGINES.clear()
    for d, engine, label in known:
        if (hub / d).exists():
            ENGINES[label] = engine
    if kk_turbo.exists():                              # local, outside git
        ENGINES["Kazakh Whisper turbo — accurate, but 22 s per phrase"] = str(kk_turbo)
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
    st.header("Live call")
    kinds = [SRC_BROWSER, SRC_FILE] if REMOTE else [SRC_LOCAL, SRC_BROWSER, SRC_FILE]
    kind = st.radio("Audio source", kinds,
                    help="Put the phone on speakerphone next to the computer. \"Browser microphone\": the "
                         "browser captures the audio and sends it to wherever the app runs (needed when it "
                         "runs in the cloud, e.g. Colab). An audio file is played at real speed, as if the "
                         "call were happening now.")
    source = None
    if kind == SRC_BROWSER:
        hub = audio_hub()
        if hub.error:
            st.error(f"The audio receiver did not start: {hub.error}")
        else:
            # the widget sits right under the radio: its place on the page never changes,
            # so the browser does not reload it when the script reruns (the Start button)
            st.iframe(BM.widget_html(), height=68)
            source = BM.BrowserMicSource(hub)
    elif kind == SRC_LOCAL:
        devs = mics()
        if devs:
            dev = st.selectbox("Microphone", devs)
            source = L.MicSource(dev)
        else:
            st.error("No microphones found — choose \"Browser microphone\".")
    else:
        up = st.file_uploader("Upload a recording", type=[e[1:] for e in AUDIO_EXTS],
                              help="A call recording or a voice message. The file is saved to "
                                   f"{AUDIO_DIRS[0].relative_to(ROOT)} on the machine where the app runs.")
        chosen = None
        if up is not None:
            AUDIO_DIRS[0].mkdir(exist_ok=True)
            chosen = AUDIO_DIRS[0] / Path(up.name).name
            if not chosen.exists() or chosen.stat().st_size != up.size:
                chosen.write_bytes(up.getvalue())
        files = audio_files()
        if files:
            f = st.selectbox("File", files, format_func=lambda p: p.name,
                             index=files.index(chosen) if chosen in files else 0,
                             help=f"Files from {AUDIO_DIRS[0].relative_to(ROOT)} (your recordings) "
                                  "and from the external test, if downloaded.")
            start_s = st.number_input("Start at second", 0, 3600, 0, 5)
            source = ("file", f, start_s)
        else:
            st.info("Upload a recording above.")
    asr_name = st.selectbox("Speech recognition", cached_engines(),
                            help=("Times are per 4 s turn on a GPU. NVIDIA kk+ru was trained on Kazakh and "
                                  "Russian together, so no language needs to be chosen; on phone audio it is "
                                  "the best for Kazakh. Whisper large-v3/turbo make half as many errors in "
                                  "Russian. The first choice of a model takes up to a couple of minutes.") if GPU else
                                 ("NVIDIA kk+ru was trained on Kazakh and Russian together, no language needs to be "
                                  "chosen, and it is the fastest (~0.4 s per phrase). Whisper models on this CPU "
                                  "take from 2 s (small) to 20 s (large-v3) per phrase."))
    is_whisper = ENGINES.get(asr_name, "small") != "nemo"
    lang = LANGS[st.selectbox("Conversation language", list(LANGS), disabled=not is_whisper,
                              help="Whisper only: auto-detection runs recognition twice. "
                                   "The bilingual model needs no language.")] if is_whisper else None
    min_sil = st.slider("Pause that ends a turn, ms", 300, 1200, 400, 50,
                        help="Shorter: a faster alarm, but phrases get split more often.")

    c1, c2 = st.columns(2)
    running = bool(ss.get("live")) and ss.live.running
    if c1.button("▶ Start", disabled=source is None, type="primary", width="stretch"):
        if isinstance(source, tuple):
            with st.spinner("Reading the file…"):
                source = L.FileSource(source[1], start_s=source[2])
        start_session(source, asr_name, lang, min_sil)
        st.rerun()
    if c2.button("■ Stop", disabled=not running, width="stretch"):
        ss.live.stop()
        st.rerun()

    st.divider()
    th = st.slider("Model alarm threshold", 0.30, 0.99, float(round(acc["threshold"], 2)), 0.01,
                   help="Default: the threshold chosen on validation (FPR ≤ 5%).")
    show_rules = st.checkbox("Show keyword rules (red flags)", value=True)
    where = f"GPU {GPU_NAME}" if GPU else "CPU"
    st.caption(f"Model: {MODEL_DIR.name} · speech recognition: {asr_name} · compute: {where}. "
               "Audio is not stored; transcripts are written only to demo/live_logs "
               "on the machine where the app runs.")

st.title("🎙️ Live call")
st.markdown("Put the phone on **speakerphone** next to the computer — Qalqan listens to the conversation, "
            "transcribes it and re-estimates the risk after every phrase. It does not need to know who is speaking.")


@st.fragment(run_every=1.0)
def live_panel():
    s = ss.get("live")
    if not s:
        st.info("Choose an audio source on the left and press \"▶ Start\". To try it without a call, choose "
                "\"Audio file\": the recording is played at real speed, as if the call were happening now.")
        return
    snap = s.snapshot()
    turns = snap["turns"]

    # ── status ──
    if snap["error"]:
        st.error(f"Error: {snap['error']}")
    st_line = f"**{snap['status']}** · {fmt_t(snap['elapsed'])}"
    if s.running:
        st_line += " · 🗣️ speech" if snap["in_speech"] else " · silence"
        if snap["busy"] or snap["backlog"]:
            st_line += f" · transcribing ({snap['backlog']} in queue)"
        st_line += f" · level {snap['level_db']:.0f} dB"
    st.markdown(st_line)
    src, hs = ss.get("live_source"), None
    if isinstance(src, BM.BrowserMicSource) and s.running:
        hs = src.hub.status()
        if not hs["connected"]:
            st.warning("The browser is not sending audio: press \"🎙 Turn on microphone\" on the left and allow "
                       "microphone access.")
        elif hs["rtt_s"] is not None:
            st.caption(f"Audio comes from the browser · microphone {hs['rate']} Hz · network round trip "
                       f"{hs['rtt_s'] * 1000:.0f} ms (the delay below is counted from the audio reaching the server)")
    if (s.running and isinstance(src, (L.MicSource, BM.BrowserMicSource)) and snap["elapsed"] > 4
            and snap["level_db"] < SILENT_DB):
        if isinstance(src, BM.BrowserMicSource):
            if hs and hs["connected"]:
                st.warning("The browser microphone is silent. Check which microphone is selected "
                           "(the microphone icon in the address bar) and that it is not muted.")
        else:
            st.warning("The microphone is silent. Check that it is not muted and that Windows allows access: "
                       "Settings → Privacy & security → Microphone → \"Let desktop apps access your microphone\".")

    if not turns:
        st.caption("Turns will appear here after the first pause in speech.")
        return

    model_r = [t.risk for t in turns]
    rules_r = [t.rules for t in turns]
    alert = D.first_alert(model_r, th)
    r_alert = D.first_alert(rules_r, RULE_TH)

    left, right = st.columns([1.05, 1], gap="large")
    with right:
        if alert >= 0:
            st.error(f"**High risk of fraud** — from {fmt_t(turns[alert].end_s)} into the call "
                     f"(turn {alert + 1}). End the call and call the organisation back on its "
                     "official number. Never share SMS codes with anyone.", icon="🚨")
        elif model_r[-1] >= 0.8 * th:
            st.warning("**Caution:** the conversation looks like a scam, but the model is not sure yet.", icon="⚠️")
        else:
            st.success("**No signs of fraud.**", icon="✅")
        st.altair_chart(risk_chart([{"text": t.text} for t in turns], model_r, rules_r, th, None,
                                   show_rules, height=280), width="stretch")
        lat = L.latency_summary(turns)
        c1, c2, c3 = st.columns(3)
        c1.metric("Risk now", f"{model_r[-1]:.0%}")
        c2.metric("Delay, median", f"{lat['median_s']:.1f} s",
                  help="From the end of a phrase to the risk on screen: pause + recognition + detector.")
        c3.metric("Keyword rules", "alarm" if r_alert >= 0 else "silent")
        st.caption(f"Where the delay goes (median): pause {lat['endpoint_s']:.1f} s · "
                   f"recognition {lat['asr_s']:.1f} s · detector {lat['score_s'] * 1000:.0f} ms · "
                   f"90% of turns within {lat['p90_s']:.1f} s.")

    with left:
        st.subheader("Conversation")
        for i, t in enumerate(turns):
            with st.chat_message("speech", avatar="🎧"):
                st.markdown(t.text)
                note = (f"{fmt_t(t.start_s)} · {t.lang} · risk **{t.risk:.0%}** · "
                        f"on screen after {t.latency_s:.1f} s")
                if t.flags:
                    note += " · flags: " + "; ".join(t.flags)
                st.caption(f"{i + 1}. {note}")

    if not s.running:
        with st.expander("Delay table"):
            st.dataframe(pd.DataFrame([{
                "Turn": t.idx + 1, "Start": fmt_t(t.start_s), "Length, s": round(t.end_s - t.start_s, 1),
                "Pause, s": round(t.endpoint_wait_s, 2), "Queue, s": round(t.queue_s, 2),
                "Recognition, s": round(t.asr_s, 2), "Detector, s": round(t.score_s, 3),
                "Total, s": round(t.latency_s, 2), "Risk": f"{t.risk:.0%}", "Text": t.text}
                for t in turns]), hide_index=True, width="stretch")


live_panel()
