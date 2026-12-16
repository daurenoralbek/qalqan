# Qalqan — defence speech for the Deep Learning course

About 9 minutes at a calm pace, followed by likely questions. The *[Show: …]* notes tell
you what to put on screen; slides from `Qalqan_pitch-deck.pptx` and the live demo are enough.
All numbers come from `docs/dataset_card.md` and the code in `src/` and `demo/`.

---

## 1. The problem (≈ 40 s)

*[Show: deck slide 2]*

Good afternoon. My project is called **Qalqan**, which means "shield" in Kazakh. It is a
deep-learning system that listens to a phone call and warns the person **during the call**
that it is probably a scam, before they read out an SMS code or transfer money.

Why does this matter? According to the National Bank's Anti-Fraud Centre, about a fifth of
the 80,871 fraud incidents recorded in Kazakhstan are phone scams. Today the system is
reactive: the bank investigates after the money is gone. Keyword rules exist, but scammers
change their wording every month. So I wanted a model that understands *the manipulation
technique* rather than specific words, and that works in Kazakh, Russian and mixed speech.

## 2. How I framed it as a learning problem (≈ 1 min)

*[Show: deck slide 3, the stages of a scam call]*

A normal text classifier would read the whole call and say "scam" or "not scam". That is
useless here: by the end of the call the money is already gone. So I framed it as
**incremental classification**.

After every turn *t* the model sees the conversation so far and outputs

> **p_t = P(scam | turns 0 … t)**

To train this, every prefix of every dialogue becomes a separate training example labelled
with the dialogue's label. 5,000 dialogues give 44,580 prefixes. The early prefixes of a scam
and of a real bank call are identical — "Hello, this is your bank" — so the model learns to
output about 0.5 there, and the probability rises only as evidence accumulates: urgency,
isolation, "don't hang up", and finally the request for a code.

The key metric is therefore not accuracy but **"did the alarm fire before the request for the
code or the transfer?"**

## 3. The pipeline (≈ 30 s)

*[Show: deck slide 4, "How it works"]*

The system is a chain of three neural networks:

1. a small **voice activity detector** that cuts the audio stream into turns,
2. a **speech recognition model** that turns each turn into text,
3. the **scam detector**, a fine-tuned transformer that scores the whole conversation so far.

Let me go through them, starting with the most important one.

## 4. The detector: XLM-RoBERTa + LoRA (≈ 2 min)

The detector is built on **XLM-RoBERTa base**: a 12-layer transformer encoder, hidden size
768, 12 attention heads, about 280 million parameters. It was pre-trained with masked language
modelling on text in 100 languages, including Kazakh and Russian, with one SentencePiece
vocabulary of 250,000 tokens. That is why one model handles code-switching — a sentence that
starts in Russian and ends in Kazakh is just one token sequence for it.

**Input.** I concatenate the turns: `[CLS] turn 1 [SEP] turn 2 [SEP] … current turn [SEP]`,
up to 256 tokens. If the call is longer, I cut from the **left**, so the model always sees the
most recent turns. I deliberately do **not** tell the model who is speaking, because a real
speech recogniser on a single microphone does not know that either.

**Output.** The classification head takes the `[CLS]` representation — after self-attention it
has attended to every token in the conversation — and passes it through a dense layer and a
two-way softmax.

**Fine-tuning with LoRA.** Full fine-tuning of 280 million parameters on a few thousand
dialogues would overfit and is expensive, so I used **Low-Rank Adaptation**. The pre-trained
weights are frozen. For the query, key and value projections in all 12 layers, I learn a
low-rank update:

> **W′ = W + (α / r) · B · A**,  with A of size r × 768, B of size 768 × r, r = 16, α = 32.

B starts at zero, so training begins exactly from the pre-trained model. Per matrix that is
16 × (768 + 768) = 24,576 parameters; times 3 matrices and 12 layers gives about 885,000, plus
the classification head (about 592,000). In total **1.48 million trainable parameters — 0.5% of
the model.** The whole adapter is 5.9 MB, which matters later for federated learning.

**Training.** Cross-entropy loss, AdamW with learning rate 2·10⁻⁴ and weight decay 0.01,
linear warm-up over the first 6% of steps then linear decay, gradient clipping at 1.0,
3 epochs. Batches are grouped by length to reduce padding. I trained on a free Kaggle T4 GPU,
about 15 minutes per run, with **three random seeds** to report mean ± standard deviation
instead of one lucky run.

**From probabilities to an alarm.** Raw probabilities jump from turn to turn, so I smooth them
with an exponential moving average, r_t = 0.5 · p_t + 0.5 · r_{t−1}. The type of smoothing and
the threshold (0.58) were chosen on the validation set: the threshold allows at most 5% false
alarms on legitimate calls, and among those settings I pick the one that warns *earliest*.

## 5. Data, and the most important lesson: shortcut learning (≈ 1 min 30 s)

*[Show: deck slide 6, "three traps of synthetic data"]*

Real call recordings of bank clients cannot be published, so I generated a **synthetic corpus**:
22 scenarios in 11 topics, each scam scenario taken from an official 2026 warning by a
Kazakhstani authority, and for every scam a legitimate call on the same topic. 2,501 phrasings
in Russian and Kazakh, 5,000 dialogues.

The most valuable thing I learned is how easily a neural network finds **shortcuts**. My first
model reached ROC AUC 0.98 on my own test set. On real calls it failed: it gave a genuine bank
greeting a scam probability of 1.0. It had learned "a call about a bank means a scam", because
in my first corpus the topics were not balanced between classes.

I found and fixed three such shortcuts:

1. **Topic leak** — fixed by pairing every scam topic with a legitimate call on the same topic.
2. **Template leak** — test sentences were built from the same templates as training ones. I
   fixed it with a **group-aware split**: phrasings that share more than half of their character
   4-grams are merged into one group, and a group goes entirely to train, validation or test.
3. **Politeness leak** — words like "official" and "thank you" appeared only in legitimate
   calls. A scammer saying "install AnyDesk, it is the official support app" was rated safe.

For each one I added an automatic check: simple probes, like logistic regression on the first
turn only, must perform at chance level. If a probe can separate the classes, the data has a
shortcut. After the last fix the AUC on my own test set **dropped** from 0.85 to 0.81, while on
real calls it went **up**. For me that is the main deep-learning lesson of the project: a
metric on your own data can reward the wrong thing.

## 6. Results (≈ 1 min)

*[Show: deck slide 7]*

The model never saw real calls — not in training and not when choosing the threshold.

| Test | Qalqan | Keyword rules |
|---|---|---|
| Real vishing calls, ROC AUC | 0.80 | 0.50 |
| Real scam calls vs calls to a bank | 0.91 | 0.50 |
| Scam vs legitimate call on the same topic (hardest) | 0.67 | 0.50 |
| Same calls machine-translated into Kazakh | 0.79 | 0.51 |
| Held-out test: alarm before the request for a code | 85% | 36% |

These are means over three seeds; the spread is about ±0.01. The rules are at chance on real
speech, because real people never say the exact keywords. The weakest point is a legitimate
call on the same topic as a scam — 0.67 — and that is the main thing to improve.

## 7. Speech recognition and the streaming bug (≈ 1 min 30 s)

Speech recognition turned out to be the bottleneck. My first choice, Whisper small, made
**73%** word errors on Kazakh. I switched to **NVIDIA FastConformer**, trained on Kazakh and Russian.

FastConformer works like this. Audio is turned into an 80-band log-mel spectrogram: 25 ms
windows every 10 ms. A convolutional front-end subsamples it 8 times in time. Then come
**Conformer blocks**: self-attention captures long-range context, and depth-wise convolution
captures local acoustic patterns. On top is a **CTC head**. CTC gives, for every frame, a
probability distribution over sub-word tokens plus a special "blank" symbol. Decoding is
greedy: take the most likely symbol in each frame, merge repeats, drop blanks. There is no
autoregressive decoder, so it is fast. I exported it to ONNX with int8 quantisation: on a
laptop CPU a 4-second turn takes 0.4 s; on a T4 GPU, 0.03 s. Kazakh word error rate fell from
73% to about 11% on the FLEURS benchmark.

The voice activity detector is **Silero VAD**, a small LSTM that outputs a speech probability
every 32 ms. Here I found a real bug. The library function resets the LSTM's hidden state on
every call. That is fine for a whole file, but in live mode audio arrives in 20–60 ms chunks,
so every frame was judged with **no memory** of the past. On average the speech probability
was off by 0.53, and the beginnings of phrases were cut off. I wrote a streaming version that
carries the hidden state h, c and a 64-sample context between calls; its output now matches
whole-file processing exactly. This alone reduced recognition errors on real calls from
47.6% to 45.6%.

End to end, from the moment a person stops speaking to the risk on screen: **1.1 s** on a laptop
CPU and **0.85 s** on a GPU, most of which is just waiting 0.4 s to be sure the phrase ended.

## 8. Federated learning (≈ 45 s)

*[Show: deck slide 8]*

Banks cannot share call recordings, but they could train one model together. I simulated
three banks and used **FedAvg**: each bank fine-tunes locally for one epoch, sends only its
LoRA and head weights — 5.9 MB — the server averages them weighted by data size, and sends the
average back. Three rounds.

When each bank had seen only some of the scam schemes, a bank alone reached AUC 0.59–0.71,
FedAvg 0.76, and the impossible "all data in one place" 0.82. Federated averaging closed about
two thirds of the gap without moving a single recording. LoRA is what makes this cheap: we
exchange 0.5% of the parameters.

## 9. Demo and closing (≈ 40 s)

*[Show: the live page `http://localhost:8501/live`, or the recorded video]*

In the demo a friend plays a scammer on speakerphone, and the laptop transcribes and rescores
after every phrase. There is also an Android app that streams the call audio to the laptop and
receives a notification when the risk crosses the threshold.

To summarise: an incremental transformer classifier, parameter-efficient fine-tuning with LoRA,
a CTC speech model, a stateful streaming VAD, and federated averaging. The limitations, honestly:
the training data is synthetic; there are no public recordings of real Kazakh scam calls; and
the moment of the alarm depends on how the audio is cut into turns, so the next step is speaker
diarisation. Thank you — I am happy to answer questions.

---

## Likely questions from a deep-learning teacher

**Why not just use a large language model like GPT?**
Latency, cost and privacy. My model rescores in 15 ms on a GPU and runs inside the bank; sending
every phrase of a client's call to an external API is not allowed under personal-data law. And a
280M encoder fine-tuned for one task, with a calibrated threshold, is a better fit for a narrow
yes/no decision than a general model prompted zero-shot.

**Why LoRA and not full fine-tuning, or training only the head?**
Only the head: the frozen [CLS] vector was not trained for this task, so the model underfits.
Full fine-tuning: 280M parameters on ~5,000 dialogues overfits and needs far more memory.
LoRA adapts attention itself with 0.5% of the parameters and acts as a regulariser; and the
5.9 MB update is what banks exchange in federated learning.

**Why q, k, v and not the feed-forward layers?**
Following the original LoRA paper, adapting the attention projections gives most of the gain at
the lowest cost. Adding the feed-forward layers would roughly double the trainable parameters.
I did not test it — that is a fair ablation to do next.

**Labelling every prefix with the dialogue label is noisy — early prefixes of a scam are not yet
a scam.**
Yes, deliberately. Since the early prefixes of both classes look the same, cross-entropy pushes
the model to about 0.5 there, which is the correct answer given what it has seen. The probability
rises only when evidence appears, and calibration on validation decides where the threshold goes.

**Why XLM-RoBERTa and not multilingual BERT or a Kazakh-only model?**
XLM-R was pre-trained on much more data (CC-100), including Kazakh, and is stronger on
low-resource languages than mBERT. A Kazakh-only model would not handle Russian and mixed speech,
which is how people in Kazakhstan actually talk.

**Why ROC AUC?**
It measures ranking quality without choosing a threshold, and the threshold will be set by each
bank on its own data. For the operating point I report precision, recall, false-alarm rate and the
share of alarms before the target action.

**What happens with calls longer than 256 tokens?**
Left truncation: the model sees the most recent turns, where the pressure builds up, and the moving
average keeps memory of earlier risk. A longer context is possible, but attention cost grows
quadratically with sequence length.

**Why a moving average and not an RNN over turns?**
The transformer already reads the whole recent conversation, so smoothing only removes single-turn
spikes. A learned recurrent layer would need more data; the moving average has one parameter,
chosen on validation.

**How do you know you are not overfitting?**
Three things: a group-aware split, so test phrasings never appear in training; three seeds with a
small spread (±0.01); and, most importantly, evaluation on real calls the model never saw.

**Explain CTC in one sentence.**
CTC trains speech recognition without aligning each letter to a time frame: the network outputs a
symbol or "blank" for every frame, and the loss sums the probabilities of all frame sequences that
collapse to the correct text.

**Why did the VAD bug matter so much?**
An LSTM's prediction depends on its hidden state. Resetting the state every 40 ms turned it into a
model with no memory, so it could not tell a short pause from the end of a phrase. Carrying the
state across chunks restored its intended behaviour exactly.

**Is FedAvg private enough?**
Weights can leak some information about the training data, so in production you would add secure
aggregation or differential privacy. The experiment shows that the accuracy benefit exists; privacy
hardening is a next step.

**What would you improve first?**
Speaker diarisation, and training on turns cut exactly as in live mode. The model was trained on
clean single-speaker turns, but in live mode a turn sometimes contains both voices, and I measured
that this shifts the moment of the alarm by tens of seconds.
