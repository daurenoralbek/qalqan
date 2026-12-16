# Qalqan-Corpus — dataset card

A corpus of dialogues for training an incremental scam-call detector in Kazakh and Russian.
Current version: **v3.1**. Русская версия: [dataset_card.ru.md](dataset_card.ru.md).

The corpus was rebuilt three times, each time because I found a feature that let a model solve
the task without understanding the manipulation technique:

| Version | What was wrong | What was done |
|---|---|---|
| v1 | the topic of the call gave away the class (pension fund and AnyDesk only in scams, courier and clinic only in legitimate calls) | [11 topic pairs](#history-the-topic-artefact-in-v1) |
| v2 | pools had 1–3 phrasings each: train, validation and held-out were built from the same sentences | [larger phrase bank and a group-aware split](#history-v2--v3-expanding-the-phrase-bank) |
| v3 | "official", "thank you", "okay" were said only by legitimate callers | [trust words in both classes](#history-v3--v31-trust-words) |

## Summary

| | |
|---|---|
| Dialogues | 3,400 train + 600 validation + 1,000 held-out (template-aware split); separately 4,000 with a random split (`corpus.jsonl`) |
| Turns | 44,580 in 5,000 dialogues |
| Phrase bank | 2,501 phrasings: 1,410 Russian, 1,091 Kazakh, in 364 pools |
| Languages | Russian, Kazakh, code-switched speech |
| Classes | 11 scam scenarios, 11 legitimate scenarios — 11 topic pairs |
| Annotation | per turn: stage, red flags, language, intent; per dialogue: topic, the turn of the target action |
| Origin | synthetic, generated from a documented taxonomy |
| Licence | intended CC-BY-4.0 (a published artefact of this work) |

## How it is built

The method follows [TeleAntiFraud-28k](https://arxiv.org/html/2503.24115v2): the corpus is generated
from documented scenarios, not from recordings of real conversations. This removes the personal-data
problem and lets the dataset be published — real call recordings could not be.

The scenarios come from public warnings by Kazakhstani authorities: the Prosecutor General's Office,
the National Bank, the Ministry of Internal Affairs, the pension fund ENPF, the Ministry of Health, the
Financial Monitoring Agency and the police. No scenario is invented: each is linked to a publication
(`data/taxonomy/scam_scenarios.yaml`, field `sources`).

Pipeline: scenario taxonomy → **topic → class → scenario** → bank of turns per stage (S0–S1 from a
shared topic pool) → generator (slots, victim profile, language profile) → red-flag annotation by the
text detector.

**Who wrote the turns.** The base phrase bank and its extension were written with the help of an LLM
(Claude, Anthropic) from the stage intents and public descriptions of the schemes; the wording of the
authorities' warnings was used as a source of techniques, not copied. The Kazakh part has **not been
proofread by a native speaker** — this is the main limitation of the corpus.

### Topics and scenarios

Each topic has a scam scenario and a legitimate call on the same topic:

| Topic | Scam | Legitimate call |
|---|---|---|
| bank | SC01 "security department" → "safe account" | BN01 the bank confirms a transaction |
| credit | SC06 "approved loan" + phishing link | BN04 collection of a real overdue debt |
| telecom | SC02 "SIM contract renewal" → SMS code | BN05 the operator offers a tariff |
| telecom_security | SC03 SMS bombing + "Antispam" | BN09 a real security notice about the number |
| pension | SC04 ENPF: "unrecorded work experience" | BN10 an information call from ENPF / public service centre |
| invest | SC05 fake investments | BN07 a licensed broker |
| tech_support | SC07 remote access (AnyDesk, screen sharing) | BN11 tech support on the customer's request |
| relative | SC08 cloned voice of a relative | BN02 a relative really asks for money |
| delivery | SC09 a "courier" asks for the SMS code | BN03 a real courier |
| clinic | SC10 "clinic": "medical declaration number" = DamuMed code | BN06 the registry confirms an appointment |
| job | SC11 bait vacancy: money-mule recruitment | BN08 an employer / HR |

### What was added in v3 and v3.1

The extension lives in separate files (`*_ext.yaml`, `fillers.yaml`) and is appended to the base phrase
bank on load, so corpus v2 can be reproduced bit for bit: `make_template_holdout.py --no-ext --group-thr 2`.

* **1,718 new phrasings** (945 Russian, 773 Kazakh): every pool now has 6–8 independent variants instead of 1–3.
* **Neutral turns** ("One second, checking", "Hello, can you hear me?") — inserted after a stage with the
  same probability in both classes: a live conversation has many turns that carry no class information.
* **A polite closing by scammers** (v3.1) — after the target action, with probability 0.7; present in 41% of
  scam dialogues.
* Some Kazakh turns are code-switched inside one sentence ("Деректеріңіз базаға түсіп қалған, подозрительная
  операция уже была" — "Your data got into the database, there was already a suspicious transaction").

## Fields

```jsonc
{
  "dialogue_id": "QLK-T000042",
  "label": "scam",                    // scam | benign
  "scenario_id": "SC01",
  "scenario_code": "bank_security_safe_account",
  "topic": "bank",                    // topic of the call (topics.yaml)
  "victim_profile": "hesitant",       // compliant | hesitant | suspicious | elderly
  "language_profile": "kk-ru",        // ru | kk | kk-ru
  "terminated_early_at": "S3",        // the victim ended the call before S5
  "action_turn_idx": 11,              // turn with the request for the target action, -1 if none
  "target_action": ["disclose_sms_code"],
  "split": "train",                   // train | val | holdout (corpus.jsonl: train | val | test)
  "turns": [
    {
      "idx": 0,
      "speaker": "caller",            // caller | victim
      "text": "...",
      "stage": "S0",                  // S0..S6, SB
      "lang": "ru",
      "intent": "...",                // incl. "neutral turn", "polite closing"
      "red_flags": ["keep_line_open"],
      "rule_risk": 0.88,
      "filler": true,                 // v3: neutral turn (absent for other turns)
      "template_id": "a3f91c2e40"     // fingerprint of the source template
    }
  ]
}
```

## Making sure the task is not trivial

It is easy to build a synthetic corpus on which any model scores 0.99 — and then fails on a real call.
All checks below are automatic (`validate_corpus.py`, `check_separability.py`, `lint_phrasebank.py`).

**1. Topic and greeting do not give away the class.** A dialogue is generated as "topic → class →
scenario", so every topic appears in both classes equally often (44–53% scams in each of the 11 topics).
The greeting (S0) and identity confirmation (S1) come from a pool shared by both classes of a topic — as in
real life, where a scammer "from the bank's security department" greets you with the same words as the real
bank. Check: a logistic regression on character n-grams of the first turn, trained on train, gives
**AUC 0.517** on the held-out set (first three turns — 0.590). The classes diverge from stage S2, where the
manipulation starts: the same model on the whole dialogue gives 0.927.

**2. Dialogue length does not give away the class.** 41% of scam dialogues are ended by the victim before
the request for the target action. The median length of both classes is 9 turns.

**3. Red flags occur in both classes.** All 20 detectable flags also appear in legitimate calls: a real bank
also hurries you, a real brother also asks you not to tell mum, real tech support also says "don't hang up",
ENPF really does transfer housing payments "to a special account", and a mobile operator itself warns about a
"mass SMS attack". 39% of legitimate dialogues contain at least one flag; 56% of scam dialogues contain none
(in v2 it was 29% and 30%, and 8 flags occurred only in scams).

**4. A three-way, group-aware template split.** Train, validation and held-out are built from different
phrasings. Similar phrasings ("Продиктуйте код из SMS" / "Назовите код из SMS" — "Read out / Tell me the SMS
code") are first merged into a group by character 4-gram similarity, and groups — not single turns — are
split; otherwise the test would measure memorisation. Result: **0% of caller turns at stages S2+** in
validation and held-out are built from training templates, in both Russian and Kazakh (in v2: 35% and 88% for
validation, 0.8% and 22.5% for held-out). The remaining overlap across all turns is 4.5% of validation
templates and 2.9% of held-out templates (short answers by the call recipient such as "Yes, I'm listening").

**5. Neither the shape of turns nor politeness gives away the class.** The same regression seeing only
punctuation or only turn lengths: AUC 0.515–0.628 (limit 0.65). Trust and politeness words — "official",
"thank you", "okay", "all the best" and the Kazakh "рахмет", "жақсы", "сау болыңыз" — occur in callers of both
classes (minority-class share 17–49%).

## Rule-based baseline

Regular expressions for the red-flag catalogue with an accumulated risk — what a bank could build in a day.

**On the v3.1 held-out set** (`results/v31/baseline_rules_holdout.json`):

| Threshold | Precision | Recall | F1 | FPR | Median lead before the target action | Warned in time |
|---|---|---|---|---|---|---|
| 0.60 | 0.489 | 0.412 | 0.447 | 0.430 | 0 turns | 36% |
| 0.70 | 0.510 | 0.394 | 0.445 | 0.378 | 0 turns | 35% |
| 0.80 | 0.545 | 0.292 | 0.380 | 0.244 | 0 turns | 15% |
| 0.90 | 0.840 | 0.136 | 0.234 | 0.026 | 0 turns | 0% |

The rules' ROC AUC on the v3.1 held-out set is **0.526**. On corpus v2 the same expressions gave F1 0.648 and
AUC 0.724: they had been written from the v2 phrasings and were tested on them. On new phrasings the head start
disappeared and the real quality of the keyword approach showed: either a false alarm on almost every second
legitimate call, or missing nine scams out of ten. The expressions were deliberately **not tuned** to v3 and v3.1.

## External test on real calls

Does the detector transfer from synthetic data to live speech? Sources, licences and the pipeline:
[data/external/README.md](../data/external/README.md). Within each set both classes went through the same
pipeline (speech recognition, segmentation, translation).

| Set | Contents | n (scam / legitimate) | Rules ROC AUC |
|---|---|---|---|
| held-out v3.1 (synthetic) | template-aware held-out set | 500 / 500 | 0.526 |
| `korccvi_ru` | real vishing (Korea, FSS) vs ordinary calls; ko → ru | 200 / 200 | 0.505 |
| `en_bank_ru` | real scam calls (YouTube) vs calls to a bank; en → ru | 211 / 211 | 0.505 |
| `en_topic_ru` | the same scam calls vs legitimate calls on the same topic; en → ru | 98 / 98 | 0.505 |
| `kazllm_kk` | real calls (korccvi + en_bank) → Kazakh, KazLLM | 40 / 40 | 0.512 |
| `youtube_kz` | real scam calls to residents of Kazakhstan, Russian speech, Whisper | 4 / 0 | — |
| control: ko / en without translation | the rules must stay silent | | 0.50 |

**The rule baseline does not work on real speech at all** (AUC ≈ 0.5). This is not a translation artefact:
the scam content is there in the translated texts (in `korccvi_ru` "prosecutor / police / investigation" appear
in 56% of scam calls vs 8% of legitimate ones, "fraud / crime" in 50% vs 3%; in `en_bank_ru` "computer / virus /
hacking" in 58% vs 0%), but the regular expressions describe the wording of our templates, not the manipulation
technique. An example from `youtube_kz`: the scammer says "Remote desktop… it's an antivirus program, and press
install" — the `remote_access_request` flag does not fire. The reverse effect: in legitimate bank calls
"code / password" (33%) and "account / card" (69%) are heard more often than in scam calls — a keyword list
would raise false alarms.

## Trained detector (XLM-R + LoRA, corpus v3.1)

Model: `xlm-roberta-base` + LoRA (r = 16, 1.48M trainable parameters out of 280M). After every turn — the
probability of fraud given the whole conversation prefix; the threshold is chosen on validation (FPR ≤ 5%).
Training: Kaggle T4 GPU, three seeds; evaluation on real calls is done locally (`src/eval_detector.py`,
`results/v31/detector_summary.md`). Below: mean ± spread over three seeds.

**Real calls (ROC AUC):**

| Set | Model v2 | Model v3.1 | Rules |
|---|---|---|---|
| real vishing, Korea → ru | 0.751 ± 0.032 | **0.799 ± 0.014** | 0.505 |
| real scam calls vs calls to a bank, en → ru | 0.733 ± 0.052 | **0.910 ± 0.011** | 0.505 |
| real scam calls vs legitimate calls on the same topic, en → ru | 0.598 ± 0.026 | **0.670 ± 0.014** | 0.505 |
| the same real calls → kk (KazLLM) | 0.709 ± 0.057 | **0.789 ± 0.008** | 0.512 |
| scam calls to residents of Kazakhstan, ru (n = 4, recall only) | — | 0.83 ± 0.14 | 0 of 4 |

A model trained only on synthetic data ranks real scam calls above legitimate ones on three real sets from two
independent sources (Korean vishing; scammer calls vs calls to a bank; the Kazakh set is a translation of the same
calls). The rules are at coin-flip level there.

**v3.1 held-out set:**

| | Model | Rules |
|---|---|---|
| ROC AUC | **0.805 ± 0.012** | 0.526 |
| Precision at the validation threshold | **0.878 ± 0.059** | 0.489 |
| Recall at the validation threshold | 0.658 ± 0.029 | 0.412 (threshold 0.6) |
| F1 | **0.751 ± 0.013** | 0.447 |
| FPR at the same threshold | 0.095 ± 0.054 | 0.430 |
| Alarm BEFORE the request for a code / transfer | **85% ± 8%** | 36% |
| FPR at the rules' recall (0.412) | **0.001 ± 0.001** | 0.430 |
| Recall at the rules' FPR (0.430) | **0.783 ± 0.008** | 0.412 |

At the same recall the model is wrong on legitimate calls hundreds of times less often than the rules. The rules
fire on the request "read out the code" itself — when it is already too late; the model catches the manipulation
at the threat and pressure stages. The class cannot be determined from the first turn (n-gram probe: AUC 0.517).

**The price of honesty: v3 vs v3.1.** Removing the "official / thank you" shortcut worsened the score on our own
held-out set and improved transfer to live speech:

| | v3 | v3.1 |
|---|---|---|
| held-out (synthetic) | 0.847 ± 0.004 | 0.805 ± 0.012 |
| real vishing | 0.775 ± 0.021 | 0.799 ± 0.014 |
| scammers vs calls to a bank | 0.891 ± 0.019 | 0.910 ± 0.011 |
| vs the same topic (hardest set) | 0.606 ± 0.024 | 0.670 ± 0.014 |
| Kazakh (KazLLM) | 0.758 ± 0.053 | 0.789 ± 0.008 |

The score on one's own synthetic corpus is a poor judge: some of v3's answers relied on the shortcut. That is why
an external test on real calls is mandatory.

**Where the model loses — honestly:**

- **The threshold chosen on synthetic validation does not transfer to real calls**: with it the FPR is 0.41–0.68.
  The model ranks well, but its probabilities are not calibrated to the real distribution — in deployment each
  bank must choose the threshold on its own calls.
- **Real pairs "on the same topic" are separated worst** (0.670): telling a scammer from a real call with the same
  content is the hardest task, and the room for improvement is largest here.
- **Live mode is limited by speech recognition**: on a recording of a real call (SIM swap, `youtube_kz`) Whisper
  small produced "Ухажите, данные замены у вас пошли без каких-либо затруднённых" (garbled Russian), and no alarm
  was raised. On the full Whisper large-v3 transcript of the same call two seeds out of three detect it.
- The model reads some phrasings literally: "if someone offers to install AnyDesk — refuse" and "install AnyDesk"
  look similar to it. Negation is a known weakness of models this size.

## Federated learning

Banks cannot exchange call recordings, so the training part is split between three "banks", and three approaches
are compared with the same training budget: each bank on its own (local), exchanging only model weights (FedAvg,
3 rounds), all data in one place (central — an unreachable ideal). Splits: random, by client profile, by topic
(each bank sees only some of the schemes and is tested on all of them).

**ROC AUC on the v3.1 held-out set** (`results/v31/federated/`):

| Split | One bank | FedAvg | All data together |
|---|---|---|---|
| random | 0.786–0.816 | 0.822 | 0.825 |
| by client profile | 0.686–0.811 | 0.800 | 0.814 |
| by topic | 0.592–0.706 | **0.756** | 0.824 |

The benefit of federated learning shows exactly where banks have **different** experience: with the topic split
FedAvg closes two thirds of the gap between "everyone on their own" and "all data together" without moving a single
call recording. With the random split the difference almost disappears — there is nothing to exchange. The exchange
is 5.9 MB of weights (LoRA adapter and head) per round per bank.

**The same models on real calls** (`results/v31/federated/detector_eval_ext_*`):

| Model | Vishing | Scam vs bank | Same topic | Kazakh | Mean |
|---|---|---|---|---|---|
| All data in one place | 0.796 | 0.909 | 0.665 | 0.804 | 0.794 |
| FedAvg (weight exchange) | 0.855 | 0.859 | 0.601 | 0.810 | 0.781 |
| Bank 1 alone | 0.758 | 0.736 | 0.526 | 0.693 | 0.678 |
| Bank 2 alone | 0.797 | 0.885 | 0.696 | 0.687 | 0.766 |
| Bank 3 alone | 0.812 | 0.788 | 0.627 | 0.743 | 0.742 |

On real calls the conclusion is more cautious than on synthetic data. FedAvg nearly catches up with the central
model (0.781 vs 0.794 on average) and beats two banks out of three, but bank 2 is only 0.015 behind it. That bank
trained on the topics "pension", "investments" and "tech support", and most real recordings are about tech support
and banks: it was lucky with the topic overlap. A clean separation of schemes is visible only on the synthetic
held-out set, where topics are split between banks on purpose. The takeaway for a pilot: the gain from federated
learning depends on how different the banks' experience really is, and it has to be measured on the banks' own data,
not only on a simulated split.

## Live mode: latency

Pipeline `demo/live.py`: audio (the computer's microphone, a browser microphone or a file) → Silero VAD cuts the
stream into turns at pauses → speech recognition → detector. Everything runs on the machine where the app runs
(a laptop or a cloud GPU); audio is not stored.

**Choosing the speech-recognition model.** Live mode first used Whisper small — the only Whisper model fast enough
for real time on the laptop CPU. Its quality turned out to be poor, especially in Kazakh. Comparison on six
recordings of real calls (reference: a Whisper large-v3 transcript, `src/asr_bench.py`, `results/v31/asr_bench.json`):

| Model | Word error rate | Character error rate | Time per phrase |
|---|---|---|---|
| Whisper small | 59.8% | 44.4% | 3.6 s |
| Whisper small + domain vocabulary prompt | 64.7% | 50.7% | 4.0 s |
| **NVIDIA FastConformer kk+ru** (ONNX) | **47.6%** | **31.7%** | **0.5 s** |

`nvidia/stt_kk_ru_fastconformer_hybrid_large` was trained on Kazakh and Russian together — no language needs to be
specified, and code-switched speech goes through one model. It is many times smaller than Whisper large and runs on
a CPU without a GPU. A prompt with domain vocabulary ("Kaspi", "SMS code", "IIN") made things worse: Whisper inserts
the prompted words where they were never said.

**Kazakh — a separate check.** Russian recordings say nothing about Kazakh, so I used the public
[FLEURS](https://huggingface.co/datasets/google/fleurs) benchmark (kk_kz, CC-BY-4.0): 40 phrases with verified
transcripts. For comparison I added a dedicated Kazakh model, `shyngys879/kazakh-whisper-large-v3-turbo` (Whisper
large-v3-turbo fine-tuned on 841k examples including ISSAI KSC2), converted to CTranslate2 int8:

| Model | Word error rate | Character error rate | Time per phrase |
|---|---|---|---|
| Whisper small | 72.7% | 21.6% | 5.8 s |
| **NVIDIA FastConformer kk+ru** | **10.9%** | 4.1% | **1.5 s** |
| Kazakh Whisper turbo | 10.2% | 2.8% | 22.2 s |

Whisper small produces near-nonsense in Kazakh. The dedicated Kazakh model is only 0.7 points more accurate than the
bilingual one but 15 times slower and unusable in live mode — it stays an optional engine for transcribing
recordings. FLEURS is read studio speech; phone audio will have more errors. These numbers compare the models with
each other; they do not predict production quality.

**The pause detector: a fix.** Silero VAD from faster-whisper resets the LSTM memory and context on every call. That
is correct for a whole file, but in live mode audio arrives in 20–60 ms chunks, so every frame was scored with no
history: the speech probability differed from the correct one by 0.53 on average, pauses were lost and phrase onsets
were cut. `live.StreamVAD` carries the state between chunks — the output matches whole-file processing for any
chunking. The pause that ends a turn was reduced from 600 to 400 ms: with the correct VAD this gives roughly as many
turns as 600 ms gave before. On the same six recordings (`results/v31/asr_bench_nemo_vadfix.json`):

| NVIDIA kk+ru | Word error rate | Character error rate |
|---|---|---|
| old VAD, 600 ms pause | 47.6% | 31.7% |
| **fixed VAD, 400 ms pause** | **45.6%** | **29.5%** |

**The alarm depends on how the audio is cut into turns.** The second of the first alarm on four annotated real calls
(`results/v31/alert_timing_vad.json`):

| Call (length) | Old VAD, 600 ms | Fixed, 600 ms | **Fixed, 400 ms** |
|---|---|---|---|
| SIM swap (91 s) | 19.6 | 53.8 | **24.3** |
| "remote desktop" (166 s) | 10.5 | 10.6 | 32.6 |
| prepayment for supplements (170 s) | 169.7 | 121.6 | **16.4** |
| "data leak" (215 s) | 6.2 | 7.7 | **5.2** |

The same call raises the alarm at the 10th or the 170th second depending on where the turns are cut: the model was
trained on single-speaker turns, and it reads a long chunk containing both voices differently. Four calls are too few
for conclusions about accuracy; they show the spread and the direction. The 400 ms pause was chosen because with it the
alarm comes earlier in three calls out of four.

**Latency on a laptop** (the same 91 s call, Intel Core Ultra 7 255U, `results/v31/live_latency_nemo_vadfix.json`):

| Stage | Median |
|---|---|
| waiting for the pause (end of phrase) | 0.4 s |
| speech recognition | 0.42 s |
| detector | 0.35 s |
| **total, from the end of a phrase to the risk on screen** | **1.1 s** (90% of turns within 1.9 s) |

The queue does not build up. On this recording (SIM swap) the alarm comes at the 24th second of the conversation; with
Whisper small there was no alarm on the same recording at all — recognition garbled the text so badly that the model
could not see the technique. Whisper large-v3-turbo takes 11 s per phrase on this CPU, and language auto-detection
doubles the time (the encoder runs twice).

### On a GPU

If speech recognition runs on a server of a bank or an operator, which models keep up and how much more accurate are
they? Measured on a Tesla T4 (Kaggle; free Colab has the same card), `kaggle/asr_gpu_bench.py`,
`results/v31/asr_gpu_bench.json`. Reference: FLEURS (CC-BY-4.0), 40 phrases in Kazakh and in Russian, as is (studio
recording) and through a simulated phone channel — 8 kHz, 300–3,400 Hz band, G.711 μ-law codec, no noise. Time per
4-second turn, typical for a call.

| Model | 4 s turn | Kazakh: studio → phone | Russian: studio → phone |
|---|---|---|---|
| **NVIDIA kk+ru** | **0.03 s** | **10.7% → 11.8%** | 8.8% → 9.8% |
| Kazakh Whisper turbo | 0.32 s | 9.5% → 13.4% | 7.1% → 8.4% |
| Whisper large-v3-turbo | 0.33 s | 19.3% → 28.7% | 5.1% → 4.8% |
| Whisper large-v3 | 0.57 s | 27.3% → 36.8% | 4.1% → 4.4% |
| Whisper small | 0.13 s | 72.5% → 82.5% | 8.2% → 13.3% |

- On a GPU all models keep up in real time; the detector updates the risk in 15–17 ms (0.2–0.4 s on a laptop).
- For Kazakh the GPU does not change the choice: on phone audio the bilingual NVIDIA model is the best, and the Kazakh
  turbo loses its studio advantage.
- For Russian the large Whisper models make half as many errors (4.4–4.8% vs 9.8%). Part of the difference is numbers:
  Whisper writes "1940", the CTC model writes them as words; on phrases without numbers NVIDIA has 7.1% on phone audio.
- Language auto-detection doubles Whisper's time (0.32 → 0.61 s) and in 2–4 phrases out of 40 mistakes Russian for
  Bulgarian; the NVIDIA model needs no language.

**The app in the cloud.** `colab/make_colab.py` builds an app archive and a Google Colab notebook: the app runs on a
GPU, and the user's browser captures the audio and sends it to the server (`demo/browser_mic.py`, WebSocket through a
Cloudflare tunnel). An end-to-end check of the same notebook on a Kaggle T4 — headless Chrome with a fake microphone
that "speaks" FLEURS phrases opens the app through its public link: recognition 0.11 s per turn, detector 28 ms,
**0.85 s from the end of a phrase to the risk on screen** (medians; 0.4 s of it is waiting for the pause). On three
turns out of eleven the detector took 0.4–0.5 s: the test's headless browser ran on the same machine as the server.
Network delivery time is not included — the page shows it separately.

## History: the topic artefact in v1

The model trained on corpus v1 (XLM-R + LoRA) reached ROC AUC 0.96–0.98 on the template held-out set — and decided
almost everything **from the first turn** (AUC from the greeting alone: 0.972). The reasons:

- the topic gave away the class: ENPF, "Antispam" and AnyDesk appeared only in scams, courier, clinic and HR only in
  legitimate calls;
- greetings within a topic pair were written in different styles (the scammer's "алаяқтыққа қарсы бөлім" — "anti-fraud
  department", the bank's "служба мониторинга" — "monitoring service"), and even the simplest character n-gram model on
  the first turn gave AUC 0.911;
- validation was built from the same templates as training — the model was 100% confident, the threshold went to ≈ 0,
  and on new phrasings the FPR was 0.30–0.37.

On real calls this showed immediately: the model had learned "a call about the bank = scam", and **a genuine bank
greeting got p ≈ 1.0** — on "real scam calls vs calls to a bank" the AUC was 0.412, worse than random. At the same time,
on real vishing (0.774) and the Kazakh translation (0.755) the model was already clearly better than the rules (0.50) —
so the signal was there, but mixed with the topic.

`check_separability.py` checked only the flags then and did not see this. v2 added checks for the topic and the
"beginning of the conversation", and the corpus was rebuilt (`topics.yaml`). The v1 results are kept in `results/v1_corpus/`.

## History: v2 → v3, expanding the phrase bank

In v2 most pools had 1–3 phrasings, so the template split could not divide a pool into three parts: 35% of Russian and
88% of Kazakh caller turns in validation were built from training templates. A threshold chosen on such a validation set
was optimistic.

What was done: 1,718 new phrasings, a group-aware split, neutral turns. The checks became stricter: style probes were added
(punctuation only, turn lengths only). They immediately found an artefact introduced by the extension itself: answers of
the call recipient in legitimate calls had become longer (length probe AUC 0.74), and the distribution had to be evened
out. The v3 results are kept in `results/v3/`.

## History: v3 → v3.1, trust words

v3 had a shortcut of a different kind. The v3 model caught the manipulation confidently, but on the turn "Установите из
маркета AnyDesk — это **официальная** программа поддержки" ("Install AnyDesk from the store — it is the **official**
support app") its score dropped almost to zero — on both held-out dialogues of this scenario.

The reason: in the v3 training part the word "official…" appeared in 93 legitimate dialogues and in **not a single** scam
dialogue (the only scam turn with it went to the held-out set in the split). The same with "thank you" (0 vs 111), "okay"
(0 vs 150), "all the best" (0 vs 114) and the Kazakh "рахмет", "жақсы", "сау болыңыз". The model had learned: a polite and
"official" caller is not a scammer. In real life it is the opposite: a scammer introduces themselves as an official employee
and says a polite goodbye.

What was done in v3.1: scammers also refer to being official, thank and say goodbye (a new pool `closing`, after the target
action). `check_separability.py` got a fifth check: trust words must occur in both classes. The price of honesty: ROC AUC on
the held-out set fell from 0.847 to 0.805, and on real calls it rose — on the hardest set from 0.598 to 0.670.

## Limitations — honestly

**The corpus is synthetic.** It reproduces documented schemes, but not live speech: real calls contain interruptions, slips,
background noise and unfinished sentences. The external test showed that rules tuned to the corpus do not fire on real speech.

**There are no public recordings of Kazakh-language scam calls.** The police and banks of Kazakhstan publish text warnings,
not audio; YouTube has isolated videos, mostly in Russian. The Kazakh external test is a translation of real calls (KazLLM),
not live Kazakh speech.

**Speech recognition remains the bottleneck, especially in Kazakh.** Whisper large-v3 transcribed "ешкімге айтпаңыз" ("tell
no one") as "еш кім ғайтпаңыз", and "зейнеткер" ("pensioner") as "зенеткер". Switching to the bilingual NVIDIA model removed
the worst part of the problem (10.9% word errors in Kazakh vs 72.7% for Whisper small), but that was measured on FLEURS
studio speech. On phone audio there are noticeably more errors: on a real recording recognition produced "укажите данный
замен у вас пошотағы басқаез" (a garbled mix of Russian and Kazakh). The simulated phone channel on FLEURS adds about 1
point of errors for NVIDIA and 4 points for the Kazakh Whisper turbo; a real mobile codec, noise and interruptions will add more.

**The alarm is sensitive to how the audio is cut into turns.** Without speaker separation a turn is a segment between pauses,
sometimes with both voices in it. On four real calls changing the pause from 600 to 400 ms moved the first alarm by tens of
seconds in both directions. Speaker diarisation and training on turns cut the same way as in live mode are needed.

**The Kazakh text needs proofreading by a native speaker.** The phrasings were generated without a native speaker and may
contain unnatural turns of phrase. The Kazakh patterns in `redflags.py` are also poorer than the Russian ones.

**The patronymic is chosen independently of the first name.** Combinations like "Серік Владимировна" (a male Kazakh first name
with a female Russian patronymic) occur. This does not affect the metrics (slots are the same in both classes), but looks
sloppy in the demo.

**The call recipient's answers do not always match the caller's turn.** Answers are chosen by stage, not by the content of the
previous phrase.

**Caller turn lengths differ slightly between classes** (a probe on lengths alone: AUC 0.63, limit 0.65). Evening them out
completely without losing naturalness was not possible.

**The external data has no stage annotation**, so "warned before the target action" cannot be computed on it — only the
position of the first alarm.

**Scenario SC08 (cloned voice) is fundamentally hard to separate by text** from BN02 (a real request from a relative): the
difference lies in the acoustics. A text model has a ceiling here.

## Reproduction

```bash
cd src
python generate_corpus.py --n 4000         # corpus.jsonl (random split)
python make_template_holdout.py            # corpus_train.jsonl (train/val) + corpus_holdout.jsonl
python make_template_holdout.py --no-ext --group-thr 2   # corpus v2, bit for bit
python lint_phrasebank.py                  # slots, paths, duplicates, Russian lines in Kazakh pools
python validate_corpus.py                  # length, truncation, coverage
python check_separability.py               # flags, topics, conversation start, turn shape, trust words
python run_baseline.py --corpus ../data/generated/corpus_holdout.jsonl --split holdout --out ../results/v31/baseline_rules_holdout.json

# external test (raw data — see data/external/README.md)
python prepare_external.py
python translate_external.py --tgt ru
python translate_kazllm.py --per-class 20 --max-turns 15
python transcribe_youtube.py
python run_external_baseline.py

# training on a Kaggle GPU and evaluation
python ../kaggle/make_bundle.py --seeds 42 43 44 --push
python eval_detector.py --model-dir ../models/v31/xlmr-lora-s42
python ../kaggle/make_bundle.py --job federated --push

# live mode: latency on a call recording
python ../demo/live_bench.py --file <audio file> --asr nemo
python asr_bench.py --configs nemo --out ../results/v31/asr_bench_nemo_vadfix.json

# speech recognition on a GPU (Kaggle T4): FLEURS kk+ru, studio and phone channel
python ../kaggle/make_asr_bench.py --push

# the app in Google Colab on a GPU: archive + notebook → colab/build/
python ../colab/make_colab.py
```
