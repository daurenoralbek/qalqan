"""
Qalqan — demo of the incremental scam-call detector.

Two pages:
  * "Turn by turn" — examples from the held-out set and your own dialogue, turn by
    turn; after each turn the model (XLM-RoBERTa + LoRA) re-estimates the risk from
    everything said so far, next to a rule baseline built on red flags;
  * "Live call" (live_page.py) — audio from a microphone or a file, speech
    recognition and risk in real time.

    streamlit run demo/app.py
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Qalqan — scam-call detector", page_icon="🛡️", layout="wide")

from common import (C_MODEL, D, MODEL_DIR, RULE_TH, load, plural, redflags,  # noqa: E402,F401
                    risk_chart, score_last)

EXAMPLES = json.load(open(Path(__file__).parent / "examples.json", encoding="utf-8"))["examples"]
SPEAKER = {"caller": ("Caller", "📞"), "victim": ("Call recipient", "🙋")}


# ─────────────────────────────────────────────────────────────────────────
def state():
    ss = st.session_state
    ss.setdefault("turns", [])        # [{speaker, text, en}]
    ss.setdefault("p", [])            # raw model p_t
    ss.setdefault("example", None)    # example index or None
    ss.setdefault("pos", 0)           # how many turns of the example have been played
    return ss


def add_turn(ss, speaker, text, en=None):
    model, enc, _ = load()
    ss.turns.append({"speaker": speaker, "text": text.strip(), "en": en})
    ss.p.append(score_last(model, enc, ss.turns))


def reset(ss, example=None):
    ss.turns, ss.p, ss.example, ss.pos = [], [], example, 0


def play(ss, n=None):
    ex = EXAMPLES[ss.example]
    end = len(ex["turns"]) if n is None else min(len(ex["turns"]), ss.pos + n)
    while ss.pos < end:
        t = ex["turns"][ss.pos]
        add_turn(ss, t["speaker"], t["text"], t.get("en"))
        ss.pos += 1


def apply_query(ss):
    """Links for videos and checks: ?example=1&play=all (or play=5)."""
    if ss.get("query_done"):
        return
    ss.query_done = True
    q = st.query_params
    if "example" in q:
        try:
            i = int(q["example"]) - 1
        except ValueError:
            return
        if 0 <= i < len(EXAMPLES):
            reset(ss, i)
            if "play" in q:
                play(ss, None if q["play"] == "all" else int(q["play"]))


# ─────────────────────────────────────────────────────────────────────────
def dialogue_page():
    ss = state()
    model, enc, meta = load()
    acc = meta["accumulator"]
    apply_query(ss)

    # ── sidebar ──
    with st.sidebar:
        st.header("Examples")
        st.caption("From the held-out set: the model never saw these phrasings during training.")
        titles = ["— your own dialogue —"] + [e["title_en"] for e in EXAMPLES]
        cur = 0 if ss.example is None else ss.example + 1
        choice = st.selectbox("Dialogue", range(len(titles)), index=cur, format_func=lambda i: titles[i])
        if choice != cur:
            reset(ss, None if choice == 0 else choice - 1)
            st.rerun()
        if ss.example is not None:
            ex = EXAMPLES[ss.example]
            left = len(ex["turns"]) - ss.pos
            c1, c2 = st.columns(2)
            if c1.button("▶ Next turn", disabled=left == 0, width="stretch"):
                play(ss, 1)
                st.rerun()
            if c2.button("⏩ To the end", disabled=left == 0, width="stretch"):
                with st.spinner("The model is listening…"):
                    play(ss)
                st.rerun()
            st.caption(f"Played {ss.pos} of {len(ex['turns'])} turns. "
                       f"Ground truth: **{'scam' if ex['label'] == 'scam' else 'legitimate call'}**")
        if st.button("↺ Start over", width="stretch"):
            reset(ss, ss.example)
            st.rerun()

        st.divider()
        th = st.slider("Model alarm threshold", 0.30, 0.99, float(round(acc["threshold"], 2)), 0.01,
                       help="Default: the threshold chosen on validation (FPR ≤ 5%).")
        show_rules = st.checkbox("Show keyword rules (red flags)", value=True)
        with st.expander("How it works"):
            st.markdown(
                "After every turn the **XLM-RoBERTa + LoRA** model estimates the probability of fraud "
                "from everything said so far. It was trained on the synthetic Qalqan corpus (11 topics, "
                "each with a scam and a legitimate scenario), so it reacts to the **manipulation "
                "technique**, not to the topic of the call.\n\n"
                "The rules are regular expressions for 20 red flags — what a bank could build in a day. "
                "They fire on keywords, and so either late (on the request for the code itself) or "
                "falsely (when real tech support says \"don't hang up\").")
        st.caption(f"Model: {MODEL_DIR.name} · accumulator {acc['mode']}")

    # ── header ──
    st.title("🛡️ Qalqan")
    st.markdown("**A scam-call detector that warns you before you read out the code.** "
                "Kazakh, Russian and code-switched speech. · *Алаяқтық қоңырауларды нақты уақытта анықтау.*")

    col_chat, col_risk = st.columns([1.05, 1], gap="large")

    model_r = D.accumulate(ss.p, acc["mode"], acc["a"]) if ss.p else []
    rules_r = redflags.RuleBaseline(threshold=RULE_TH).score_dialogue(ss.turns) if ss.turns else []
    action_idx = None
    if ss.example is not None and EXAMPLES[ss.example]["action_turn_idx"] >= 0:
        action_idx = EXAMPLES[ss.example]["action_turn_idx"]

    # ── dialogue ──
    with col_chat:
        st.subheader("Conversation")
        if not ss.turns:
            st.info("Pick an example on the left and press \"Next turn\" — or type your own "
                    "conversation below, one turn at a time.")
        for i, t in enumerate(ss.turns):
            name, icon = SPEAKER[t["speaker"]]
            with st.chat_message(name, avatar=icon):
                st.markdown(t["text"])
                if t.get("en"):
                    st.markdown(f"<span style='color:#6b6a65;font-size:0.9em'><i>{t['en']}</i></span>",
                                unsafe_allow_html=True)
                flags = redflags.explain(redflags.detect(t["text"]))
                note = f"model risk after this turn: **{model_r[i]:.0%}**"
                if flags:
                    note += " · flags: " + "; ".join(flags)
                st.caption(f"{i + 1}. {name} · {note}")
        speaker = st.radio("Who is speaking", ["caller", "victim"], horizontal=True,
                           format_func=lambda s: SPEAKER[s][0])

    text = st.chat_input("Next turn of the conversation (Russian or Kazakh)…")
    if text:
        if ss.example is not None:
            ss.example = None               # manual input continues as your own dialogue
        add_turn(ss, speaker, text)
        st.rerun()

    # ── risk ──
    with col_risk:
        st.subheader("Risk over the conversation")
        if ss.turns:
            m_alert = D.first_alert(model_r, th)
            r_alert = D.first_alert(rules_r, RULE_TH)
            if m_alert >= 0:
                msg = (f"**High risk of fraud** — from turn {m_alert + 1}. "
                       "End the call and call the organisation back on its official number. "
                       "Never share SMS codes with anyone.")
                st.error(msg, icon="🚨")
                if action_idx is not None and m_alert < action_idx:
                    k = action_idx - m_alert
                    st.caption(f"The alarm came {k} {'turn' if k == 1 else 'turns'} "
                               "before the request for a code / transfer.")
            elif model_r[-1] >= 0.8 * th:
                # the model stays near 0.5 while things are unclear (greeting) — no reason to scare
                st.warning("**Caution:** the conversation looks like a scam, but the model is not sure yet.",
                           icon="⚠️")
            else:
                st.success("**No signs of fraud.**", icon="✅")

            st.altair_chart(risk_chart(ss.turns, model_r, rules_r, th, action_idx, show_rules),
                            width="stretch")

            c1, c2 = st.columns(2)
            c1.metric("Model risk now", f"{model_r[-1]:.0%}",
                      delta=f"{(model_r[-1] - model_r[-2]) * 100:+.0f} pp" if len(model_r) > 1 else None,
                      delta_color="inverse")
            c2.metric("Keyword rules", "alarm" if r_alert >= 0 else "silent",
                      help=f"Rules threshold {RULE_TH:.0%}" + (f", alarm from turn {r_alert + 1}"
                                                               if r_alert >= 0 else ""))

            st.markdown("**Why**")
            if len(ss.p) > 1:
                jumps = [ss.p[i] - ss.p[i - 1] for i in range(1, len(ss.p))]
                j = max(range(len(jumps)), key=lambda k: jumps[k]) + 1
                if jumps[j - 1] > 0.1:
                    shown = ss.turns[j].get("en") or ss.turns[j]["text"][:90]
                    st.markdown(f"- Model: the risk rose most at turn **{j + 1}** "
                                f"(+{jumps[j - 1] * 100:.0f} pp): “{shown}”")
            fl = [(i, redflags.explain(redflags.detect(t["text"]))) for i, t in enumerate(ss.turns)]
            fl = [(i, f) for i, f in fl if f]
            if fl:
                for i, f in fl:
                    st.markdown(f"- Red flag, turn {i + 1}: {', '.join(f)}")
            else:
                st.markdown("- No red flags in the text.")
            with st.expander("Table: risk per turn"):
                st.dataframe(pd.DataFrame({
                    "Turn": range(1, len(ss.turns) + 1),
                    "Speaker": [SPEAKER[t["speaker"]][0] for t in ss.turns],
                    "Model risk": [f"{r:.0%}" for r in model_r],
                    "Rules": [f"{r:.0%}" for r in rules_r],
                    "Text": [t["text"] for t in ss.turns],
                    "English": [t.get("en") or "" for t in ss.turns],
                }), hide_index=True, width="stretch")
        else:
            st.caption("The risk chart will appear here.")

    st.caption("Qalqan is a research prototype. The model was trained only on a synthetic corpus; on real "
               "calls its ROC AUC is 0.67–0.91 versus 0.50 for keyword rules. Not financial or legal advice.")


pg = st.navigation([
    st.Page(dialogue_page, title="Turn by turn", icon="💬", default=True),
    st.Page("live_page.py", title="Live call", icon="🎙️", url_path="live"),
])
pg.run()
