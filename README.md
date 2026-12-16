# Qalqan — real-time scam-call detection for Kazakh, Russian and code-switched speech

**Qalqan** (Kazakh for *shield*) listens to a phone call and warns the person **while the call is
still going on** — before they read out an SMS code, move money to a "safe account" or install a
remote-access app. It recognises speech in Kazakh, Russian and the mix of both that people in
Kazakhstan actually speak. After every phrase it re-estimates the probability that the call is a
scam and explains which manipulation tactic it heard.

> Author: **Dauren Oralbek**, 4th-year Statistics and Data Science, SDU University (Almaty).
> Supervisor: Kuralay Apseit. Built in 2026.
> Русская версия описания: [README.ru.md](README.ru.md).

| | |
|---|---|
| **Task** | Incremental (turn-by-turn) classification of a phone conversation: scam vs legitimate, with an alarm *before* the target action |
| **Model** | XLM-RoBERTa-base + LoRA (1.48M of 280M parameters trained), speech recognition with NVIDIA FastConformer (kk+ru) |
| **Data** | 5,000 synthetic dialogues built from official 2026 fraud warnings (no personal data); evaluation on **1,102 real calls** from 5 external test sets |
| **Key results** | Real calls: ROC AUC **0.67–0.91** vs 0.50 for keyword rules · Held-out test: alarm before the code request in **85%** of detected scams (rules: 36%) · **1.1 s** from the end of a phrase to the risk on screen on a laptop CPU, 0.85 s on a GPU |

### Demo

**A scam call** — a fake "tech support" caller (Russian). The model (blue) crosses the alarm threshold
at turn 3, three turns before the caller asks the victim to read out a code; the keyword rules (orange)
react only later. The vertical line marks the request for the code.

![Scam call: the model raises the alarm at turn 3, before the request for the code](docs/images/demo_scam_call.png)

**A legitimate call** — a real internet-provider support call, in Kazakh. The model's risk falls as the
conversation turns out to be ordinary, while the keyword rules raise a false alarm on the phrase
"don't hang up".

![Legitimate call: the model stays calm, the keyword rules raise a false alarm](docs/images/demo_legit_call.png)

Both dialogues come from the held-out test set: the model never saw these phrasings. The calls are in
Russian and Kazakh; each turn is shown with an English translation.

---

## 1. Problem

The Anti-Fraud Centre of the National Bank of Kazakhstan recorded **80,871** fraud-related incidents
(as of 1 January 2026); **22%** were phone scams. The existing process is reactive: an incident is
investigated after the victim has already disclosed a code or transferred money. Keyword rules exist,
but scammers change their wording every month, and real speech almost never matches a fixed
phrase.

Two things make the task hard:

1. **Timing.** Classifying a call *after* it ends is useless — the money is already gone. The system
   must decide on a growing prefix of the conversation and fire early, without crying wolf on
   ordinary bank calls.
2. **Language.** Kazakh is a low-resource language; calls switch between Kazakh and Russian inside
   one sentence; and there are **no public recordings of real Kazakh-language scam calls**.

## 2. How it works

```mermaid
flowchart LR
    A[Phone call<br/>speakerphone] --> B[Silero VAD<br/>streaming LSTM<br/>cuts audio into turns]
    B --> C[FastConformer CTC<br/>kk + ru speech-to-text]
    C --> D[XLM-RoBERTa + LoRA<br/>p_t = P scam given turns 0..t]
    D --> E[Risk accumulator<br/>EWMA + calibrated threshold]
    E --> F[Alarm on screen<br/>or phone notification]
    C --> G[Red-flag detector<br/>20 tactic patterns, ru + kk]
    G --> F
```

### 2.1 Speech processing

| Step | What happens | Model |
|---|---|---|
| Audio in | Microphone of a laptop, a browser tab, or an Android phone (speakerphone), 16 kHz mono, streamed in 20–60 ms chunks | — |
| Turn segmentation | A turn ends after 400 ms of silence. The voice-activity model outputs a speech probability every 32 ms | **Silero VAD** (small LSTM). I fixed a streaming bug: the library resets the LSTM state on every call, so each 40 ms chunk was judged without memory (speech probability off by 0.53 on average, phrase onsets cut). `demo/live.py: StreamVAD` carries the hidden state between chunks and matches whole-file output exactly |
| Speech recognition | 80-band log-mel features (25 ms window, 10 ms hop) → convolutional subsampling ×8 → Conformer blocks (self-attention + depth-wise convolution) → CTC head; greedy decoding (argmax per frame, merge repeats, drop blanks) | **NVIDIA FastConformer hybrid, Kazakh + Russian** (`nvidia/stt_kk_ru_fastconformer_hybrid_large`), ONNX, int8 on CPU. One bilingual model, so no language selection |

Speaker roles are **not** used: a single microphone and a real recogniser do not know who is
speaking, so the detector was trained without them.

### 2.2 The detector: why the risk goes up

The detector answers one question after every turn *t*:

> **p_t = P(scam | turns 0 … t)**

- **Input.** `[CLS] turn₁ [SEP] turn₂ [SEP] … turnₜ [SEP]`, up to 256 tokens, truncated from the left so
  the most recent turns are always kept.
- **Encoder.** XLM-RoBERTa-base: 12 layers, hidden size 768, 12 heads, a 250k SentencePiece vocabulary
  shared by 100 languages — Kazakh, Russian and code-switching are one token sequence.
- **Head.** The `[CLS]` vector → dense layer → 2-way softmax.
- **Fine-tuning with LoRA.** The pre-trained weights are frozen. On the query, key and value
  projections of all 12 layers a low-rank update is learned: **W′ = W + (α/r)·B·A**, r = 16, α = 32.
  Together with the classification head that is **1.48M trainable parameters (0.5%)**; the adapter
  file is 5.9 MB.
- **Training signal.** Every prefix of every dialogue is a training example with the dialogue's label
  (5,000 dialogues → 44,580 prefixes). The opening turns of a scam and of a real bank call are the
  same ("Hello, this is your bank"), so the model learns p ≈ 0.5 there. The probability rises only as
  the conversation moves through the stages of a scam script:

| Stage | What the caller does |
|---|---|
| S0 Contact | Introduces themselves as a bank, operator, pension fund, police, courier… |
| S1 Trust | Uses real details, official tone |
| S2 Threat or lure | "A loan was taken in your name", "your SIM will be blocked", "guaranteed profit" |
| S3 Isolation and time pressure | "Don't hang up", "don't tell anyone", "you have 10 minutes" |
| S4 Escalation | Hands over to a "police officer" or "security department" |
| S5 Target action | Asks for the SMS code, a transfer, card data, or a remote-access app |
| S6 Extraction | Consolidates control |

  The goal is an alarm at **S3**, before the request at S5. Legitimate calls on the same topics end
  with a normal closing instead (stage SB).

- **From probability to alarm.** Per-turn probabilities are smoothed with an exponential moving
  average r_t = 0.5·p_t + 0.5·r_{t−1}. The smoothing type and the threshold (0.576) are chosen on the
  validation set: among settings that keep false alarms on legitimate calls ≤ 5%, the one that warns
  earliest before the target action wins.

### 2.3 Fraud indicators and explanations

The taxonomy defines **23 red flags**; 20 of them can be detected in text and have patterns in
Russian and Kazakh (`src/redflags.py`): SMS-code request, "safe account", remote-access app, screen
sharing, "don't hang up", secrecy demand, hand-over to an "officer", guaranteed returns, a loan you
did not take, time pressure, requests for card or ID data, unsolicited link, "you cannot call back",
emotional pressure, exit fee, scarcity, threat of disconnection, device lock-out, benefit lure,
manufactured urgency. The other three (exploiting a real recent event, targeting the elderly, voice
anomaly) need context or audio.

**How explanations are produced.** Next to the model's risk curve the interface shows, in plain
language, which tactics were heard in each turn — for example *"Asks for the code from an SMS"* or
*"Demands that you don't hang up"* — and points to the turn where the model's risk rose the most. The
tactic names come from the transparent red-flag layer. They **do not** produce the model's decision;
they tell the user *why the call looks dangerous*. Attributing
the neural model's own decision to specific words (e.g. integrated gradients) is listed as future work.

## 3. Methodology

### 3.1 Training data: a synthetic corpus without personal data

Real call recordings of bank clients cannot be published, so the corpus is generated from a documented
taxonomy (`data/taxonomy/`), following the approach of TeleAntiFraud-28k:

- **11 scam scenarios**, each tied to an official 2026 warning by a Kazakhstani authority (National
  Bank, Prosecutor General's Office, Ministry of Internal Affairs, the pension fund ENPF, Ministry of
  Health, Financial Monitoring Agency, police): fake bank security, SIM-swap, SMS-bombing + "Antispam",
  pension fund, fake investments, unrequested loan, remote-access "support", AI voice cloning of a
  relative, fake courier, "medical declaration number", money-mule recruitment.
- **11 legitimate scenarios on the same topics** (a real bank call, a real courier, a real HR call…) —
  the model must learn the manipulation, not the topic.
- **2,501 phrasings** (1,410 Russian, 1,091 Kazakh) in 364 pools; dialogues in Russian, Kazakh and
  mixed speech. The phrasings were written with the help of an LLM (Claude) from the stage intents and
  public descriptions of the schemes; the Kazakh part has not yet been proofread by a native speaker.
- **5,000 dialogues**: 3,400 train / 600 validation / 1,000 held-out test (500 scam, 500 legitimate).

### 3.2 Guarding against shortcut learning

The first model reached ROC AUC 0.98 on its own test set — and on real calls gave a genuine bank
greeting a scam probability of 1.0. It had learned "a call about a bank = scam". Three such shortcuts
were found and removed, and each now has an automatic check (`src/check_separability.py`):

| Shortcut | Fix | Check |
|---|---|---|
| Topic gave away the class (v1) | Every scam topic paired with a legitimate call on the same topic | A classifier on the first turn alone: AUC 0.911 → 0.517 |
| Test sentences reused training templates (v2) | **Group-aware split**: phrasings sharing > 50% of character 4-grams are merged into a group, and a group goes entirely to train, validation or test | 0% of manipulative caller turns in test come from training templates (was up to 88%) |
| Politeness words ("official", "thank you") only in legitimate calls (v3) | Added to both classes | All 11 trust markers appear in both classes |

Fixing the last shortcut **lowered** the score on the synthetic test (0.85 → 0.81) and **raised** it on
every real-call set — evidence that the metric on one's own data can reward the wrong thing.

### 3.3 Training

AdamW (learning rate 2·10⁻⁴, weight decay 0.01), linear warm-up over 6% of steps then linear decay,
gradient clipping 1.0, cross-entropy loss, 3 epochs, length-bucketed batches of 32, best epoch chosen
on validation. Trained on a free Kaggle T4 GPU (~15 minutes per run). **Every result is reported as
mean ± standard deviation over three random seeds.**

### 3.4 Evaluation protocol

- **Held-out synthetic test** (1,000 dialogues, phrasings never seen in training) — the only set where
  the moment of the target action is annotated, so "alarm before the target action" is measured here.
- **Real calls the model never saw**, neither in training nor when the threshold was chosen:

| Set | Real conversations | Language | Source |
|---|---|---|---|
| Real vishing vs ordinary calls | 200 + 200 | ko → ru (NLLB-200) | KorCCVi: calls published by South Korea's financial regulator (FSS) |
| Real scam calls vs calls to a bank | 211 + 211 | en → ru | `rajkirant/scam-detection` (MIT) + HarperValleyBank (CC-BY-4.0) |
| Scam vs legitimate call **on the same topic** | 98 + 98 | en → ru | same (hardest set) |
| Same real calls translated into Kazakh | 40 + 40 | → kk | translated with ISSAI KazLLM-1.0-8B |
| Real scam calls to residents of Kazakhstan | 4 | ru | YouTube, transcribed with Whisper large-v3 |

  1,102 evaluated conversations in total. Raw data and translations are **not** in this repository:
  some licences forbid redistribution ([data/external/README.md](data/external/README.md)).
- **Baseline:** a keyword/regex system built on the same 20 red flags, with weights and decay.

## 4. Results

### 4.1 Held-out test: precision, recall, F1, false alarms

1,000 dialogues (500 scam / 500 legitimate), 22 scenarios, Russian, Kazakh and mixed speech; model at the
threshold chosen on validation.

| Metric | Qalqan (3 seeds) | Keyword rules |
|---|---|---|
| ROC AUC | **0.805 ± 0.012** | 0.526 |
| Precision | **0.878 ± 0.059** | 0.489 |
| Recall | **0.658 ± 0.029** | 0.412 |
| F1 | **0.751 ± 0.013** | 0.447 |
| False-positive rate (legitimate calls with an alarm) | **0.095 ± 0.054** | 0.430 |
| Alarm **before** the target action (share of detected scams) | **85% ± 8%** | 36% |
| Median lead over the target action | 2–4 turns | 0 turns |

The threshold trades earliness for silence. At the rules' recall (0.412) the model has **0.1%** false
alarms instead of 43%; at the rules' false-alarm rate (0.43) its recall is **0.783** instead of 0.412.

### 4.2 Real calls

ROC AUC measures ranking without a threshold; precision/recall/F1/FPR use the threshold chosen on
**synthetic** validation data, unchanged.

| Real-call set | n | ROC AUC model | ROC AUC rules | Precision | Recall | F1 | FPR |
|---|---|---|---|---|---|---|---|
| Vishing (ko → ru) | 400 | **0.799 ± 0.014** | 0.505 | 0.601 | 0.910 | 0.723 | 0.610 |
| Scam vs bank calls (en → ru) | 422 | **0.910 ± 0.011** | 0.505 | 0.695 | 0.924 | 0.792 | 0.411 |
| Scam vs same topic (en → ru) | 196 | **0.670 ± 0.014** | 0.505 | 0.552 | 0.823 | 0.659 | 0.677 |
| Translated into Kazakh | 80 | **0.789 ± 0.008** | 0.512 | 0.659 | 0.825 | 0.730 | 0.433 |
| Scam calls to Kazakhstan residents | 4 | — | — | 1.00 | 0.83 | — | — |

The rules detect almost nothing on real speech (recall ≤ 0.02; 0 of the 4 Kazakhstan calls): real people
never say the exact keywords. The model ranks real calls well, but **the synthetic threshold does not
transfer** — false alarms rise to 41–68%. In deployment the threshold must be calibrated on each bank's
own calls; that is part of the federated protocol below.

### 4.3 Speech recognition

Word error rate on Google FLEURS (40 phrases per language, studio audio → simulated phone channel:
8 kHz, 300–3,400 Hz, G.711 μ-law); time per 4-second turn on a Tesla T4.

| Model | Time per turn | Kazakh WER | Russian WER |
|---|---|---|---|
| **NVIDIA FastConformer kk+ru** (used) | **0.03 s** | **10.7% → 11.8%** | 8.8% → 9.8% |
| Kazakh-finetuned Whisper large-v3-turbo | 0.32 s | 9.5% → 13.4% | 7.1% → 8.4% |
| Whisper large-v3-turbo | 0.33 s | 19.3% → 28.7% | 5.1% → 4.8% |
| Whisper large-v3 | 0.57 s | 27.3% → 36.8% | 4.1% → 4.4% |
| Whisper small (first version) | 0.13 s | 72.5% → 82.5% | 8.2% → 13.3% |

On six noisy real YouTube calls the error is much higher (45.6% WER against a Whisper large-v3
reference), so recognition remains the main bottleneck.

### 4.4 Processing speed

From the moment the speaker stops to the updated risk on screen (median):

| Hardware | Pause detection | Recognition | Detector | **Total** |
|---|---|---|---|---|
| Laptop CPU (Intel Core Ultra 7 255U) | 0.40 s | 0.42 s | 0.35 s | **1.1 s** (90% of turns ≤ 1.9 s) |
| Tesla T4 GPU (Google Colab, end-to-end through a browser) | 0.40 s | 0.11 s | 0.03 s | **0.85 s** |

Most of the delay is waiting to be sure the phrase has ended. The queue does not build up in real time.

### 4.5 Federated learning

Banks cannot exchange call recordings. Three simulated banks trained one model with **FedAvg**: each
trains locally for one epoch, sends only its LoRA + head weights (**5.9 MB per round**), the server
averages them weighted by data size; 3 rounds. When each bank had seen only some of the scam schemes
(held-out test, ROC AUC, one seed):

| Bank alone | FedAvg | All data in one place (upper bound) |
|---|---|---|
| 0.592–0.706 | **0.756** | 0.824 |

Federated averaging closes about two thirds of the gap without moving a single recording. When banks
see the same schemes the benefit disappears — the gain comes from banks having *different* experience.

## 5. Technology

| Area | Tools |
|---|---|
| Models | PyTorch, Hugging Face Transformers, PEFT (LoRA), XLM-RoBERTa-base |
| Speech | NVIDIA FastConformer (ONNX Runtime, own log-mel + CTC decoding), Silero VAD, faster-whisper / CTranslate2 |
| Translation for external tests | Meta NLLB-200 (CTranslate2), ISSAI KazLLM-1.0-8B (llama.cpp) |
| Training & benchmarks | Kaggle and Google Colab (Tesla T4) |
| Demo | Streamlit, WebSocket audio streaming, Cloudflare tunnel (Colab) |
| Mobile | Android app in Kotlin (accessibility service + OkHttp WebSocket) |

## 6. Try it

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

The trained adapter (`models/v31/xlmr-lora-s42`, 5.9 MB) is in the repository; the base model and the
speech model download on first run. Two pages:

- **Turn by turn** — examples from the held-out set and your own dialogue: the risk curve of the model
  and of the rules after every turn.
- **Live call** — microphone, browser microphone or an audio file; speech recognition and risk in real
  time. Put the phone on speakerphone next to the laptop.

Other ways to run it:

- **Google Colab on a GPU:** `python colab/make_colab.py` builds a notebook and an app archive; the
  notebook prints a public link to the app (see `colab/`).
- **Android phone:** `python demo/phone_server.py` on the laptop and the app in `android/` on the phone.
  When a call is answered, the app streams the audio to the laptop over Wi-Fi and shows a notification
  when the risk crosses the threshold. Tested on a real phone (OPPO A78 5G, speakerphone). It relies on
  an accessibility service, because Android gives ordinary apps silence instead of microphone audio
  during a call; whether another phone's firmware releases the audio has to be checked on that phone.

Reproducing the experiments — corpus generation, checks, training on Kaggle, evaluation — is described
step by step in the [dataset card](docs/dataset_card.md), which also holds the full methodology and all result tables.

## 7. Repository structure

```
data/taxonomy/    stages, topics, 11 scam + 11 legitimate scenarios, red flags, phrase bank
data/generated/   the synthetic corpus (train / validation / held-out)
data/external/    manifest of the real-call test sets (raw data is not redistributed)
src/              corpus generation, leakage checks, rules baseline, training, evaluation, federated learning
demo/             Streamlit app, live pipeline (VAD → ASR → detector), phone server
android/          Android app for live protection during a call
kaggle/, colab/   GPU training and benchmarking notebooks
models/v31/       trained LoRA adapter
results/          all metrics as JSON
docs/             dataset card (full methodology), demo screenshots
```

## 8. Limitations and next steps

- **Synthetic training data.** It reproduces documented schemes but not live speech with interruptions,
  noise and unfinished sentences.
- **Kazakh phrasings are not proofread** by a native speaker and may contain unnatural wording.
- **No real Kazakh scam recordings exist publicly.** The Kazakh evaluation uses machine translations of
  real calls.
- **The threshold does not transfer** from synthetic to real calls; it must be calibrated on a bank's data.
- **Hardest case:** a legitimate call on the same topic as a scam (AUC 0.67).
- **Turn segmentation matters.** Without speaker diarisation a "turn" sometimes contains both voices;
  on real calls this moved the first alarm by tens of seconds. Next: diarisation and training on turns cut
  exactly as in live mode.
- **Negation** is read poorly ("if someone asks you to install AnyDesk — refuse" looks like the request).
- **Voice cloning** cannot be detected from text; it needs an acoustic model.
- **Explanations** describe tactics found by the red-flag layer, not the neural model's internal reasons.

## 9. References

- *Before the Warning Comes Too Late* (arXiv:2609.20223) — incremental detection and early-warning metrics.
- *ScriptMind* (arXiv:2601.13581) — crime-script stages of a scam conversation.
- *TeleAntiFraud-28k* (arXiv:2503.24115) — building an anti-fraud corpus without privacy violations.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021).
- Conneau et al., *Unsupervised Cross-lingual Representation Learning at Scale* (XLM-R, 2020).
- McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data* (FedAvg, 2017).
