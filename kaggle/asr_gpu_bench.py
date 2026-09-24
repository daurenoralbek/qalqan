"""
Қалқан — распознавание речи и детектор на видеокарте (Kaggle / Colab, T4).

Вопрос. На процессоре ноутбука в живом звонке успевает только двуязычная
CTC-модель NVIDIA; точные модели Whisper тратят 11–22 с на фразу. Если
распознавание вынести на сервер с GPU (банк, оператор связи), какие модели
успевают в реальном времени и насколько они точнее?

Эталон — google/fleurs (CC-BY-4.0): первые N фраз dev-набора на казахском
(kk_kz — те же 40 фраз, что в локальном замере на процессоре,
results/v31/asr_bench_kk.json) и на русском (ru_ru). Записи звонков сюда не
попадают: всё скачивается на машине с GPU из публичных источников.

Что меряется для каждой модели:
  * ошибки по словам и символам (WER/CER) на целых фразах FLEURS (~10 с речи);
    отдельно — на фразах без цифр: Whisper пишет «1940», CTC-модель —
    «тысяча девятьсот сороковой», и на цифрах счёт несправедлив к ней;
  * то же через телефонный канал: FLEURS — студийная запись, а звонок идёт
    на 8 кГц в полосе 300–3400 Гц через кодек G.711 μ-law. Канал
    моделируется детерминированно, без шума — это нижняя граница потерь;
  * у Whisper — с заданным языком и с автоопределением: в смешанном звонке
    язык каждой реплики заранее неизвестен;
  * время на фразу и на короткую реплику 4 с — типичный ход в звонке;
  * детектор (XLM-R base + LoRA r=16, префикс 64 и 256 токенов) — время одного
    пересчёта риска. Адаптер свежий, того же размера, что обученный:
    на время веса не влияют.

Настройки распознавания — ровно как в demo/live.py: язык задан, beam 1,
без подсказки, без VAD внутри Whisper (реплики режет Silero снаружи).

    python asr_gpu_bench.py --n 40 --out asr_gpu_bench.json
    python asr_gpu_bench.py --file моя_запись.m4a --lang kk     # своя запись
"""

import argparse
import gc
import json
import re
import statistics as st
import tarfile
import time
import traceback
from pathlib import Path

import numpy as np

SR = 16000
WORK = Path("/tmp/qalqan_bench")
LANGS = {"kk": "kk_kz", "ru": "ru_ru"}
TURN_S = 4.0

ENGINES = {
    # имя: (тип, модель)
    "nemo": ("nemo", "OpenVoiceOS/stt_kk_ru_fastconformer_hybrid_large_onnx"),
    "whisper-small": ("whisper", "small"),
    "whisper-turbo": ("whisper", "large-v3-turbo"),
    "whisper-large-v3": ("whisper", "large-v3"),
    # Whisper large-v3-turbo, дообученный на казахском (841 тыс. примеров, вкл. ISSAI KSC2)
    "kk-turbo": ("whisper-hf", "shyngys879/kazakh-whisper-large-v3-turbo"),
    # та же модель, язык определяет сама — как в смешанном звонке
    "kk-turbo-auto": ("whisper-hf-auto", "shyngys879/kazakh-whisper-large-v3-turbo"),
}
CONDITIONS = ("clean", "phone")

HALLUCINATIONS = re.compile(
    r"продолжение следует|субтитр|спасибо за просмотр|подписывайтесь|редактор|dimatorzok|"
    r"корректор|amara\.org|thanks for watching", re.I)


# ── метрики: как в src/asr_bench.py ─────────────────────────────────────
def norm(t: str) -> str:
    t = t.lower().replace("ё", "е")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def edit(a, b) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def corpus_rates(pairs):
    """Микро-WER/CER: суммарные правки / суммарная длина эталона (как в asr_bench --fleurs)."""
    we = wn = ce = cn = 0
    for hyp, ref in pairs:
        h, r = norm(hyp), norm(ref)
        we += edit(h.split(), r.split())
        wn += len(r.split())
        ce += edit(h, r)
        cn += len(r)
    return we / max(1, wn), ce / max(1, cn)


# ── эталон FLEURS ───────────────────────────────────────────────────────
def fleurs(lang: str, n: int):
    import csv
    import soundfile as sf
    from huggingface_hub import hf_hub_download
    code = LANGS[lang]
    tsv = hf_hub_download("google/fleurs", f"data/{code}/dev.tsv", repo_type="dataset")
    rows = list(csv.reader(open(tsv, encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))[:n]
    need = {r[1] for r in rows}
    out_dir = WORK / code
    if not all((out_dir / f).exists() for f in need):
        tgz = hf_hub_download("google/fleurs", f"data/{code}/audio/dev.tar.gz", repo_type="dataset")
        out_dir.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz) as tf:
            for m in tf:
                name = Path(m.name).name
                if m.isfile() and name in need:
                    (out_dir / name).write_bytes(tf.extractfile(m).read())
    items = []
    for r in rows:
        audio, sr = sf.read(out_dir / r[1], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != SR:
            import librosa
            audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
        items.append({"id": r[0], "audio": audio, "ref": r[3], "lang": lang})
    return items


def phone_channel(audio):
    """Узкополосный телефонный канал: 8 кГц, полоса 300–3400 Гц, G.711 μ-law (8 бит)."""
    from scipy.signal import butter, resample_poly, sosfiltfilt
    x = resample_poly(audio, 1, 2)
    x = sosfiltfilt(butter(4, [300, 3400], btype="band", fs=8000, output="sos"), x)
    x = np.clip(x, -1.0, 1.0)
    mu = 255.0
    y = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)       # сжатие μ-law
    y = np.round((y + 1) / 2 * 255) / 255 * 2 - 1                   # 8 бит на отсчёт
    x = np.sign(y) * np.expm1(np.abs(y) * np.log1p(mu)) / mu        # расширение
    return resample_poly(x, 2, 1).astype(np.float32)


# ── движки ──────────────────────────────────────────────────────────────
class Whisper:
    def __init__(self, model, auto=False):
        import ctranslate2
        from faster_whisper import WhisperModel
        types = ctranslate2.get_supported_compute_types("cuda")
        self.compute = next(t for t in ("float16", "int8_float32", "float32") if t in types)
        self.model = WhisperModel(model, device="cuda", compute_type=self.compute)
        self.auto = auto
        self.device = f"cuda/{self.compute}" + ("/авто-язык" if auto else "")
        self.last_lang = None

    def __call__(self, audio, lang):
        segs, info = self.model.transcribe(
            audio, language=None if self.auto else lang, beam_size=1, vad_filter=False,
            condition_on_previous_text=False, without_timestamps=True, temperature=0.0)
        self.last_lang = info.language
        parts = [s.text.strip() for s in segs if s.no_speech_prob < 0.7 and s.avg_logprob > -1.2]
        return " ".join(p for p in parts if p and not HALLUCINATIONS.search(p)).strip()


def convert_hf_whisper(repo: str) -> str:
    """Дообученный Whisper из формата transformers → CTranslate2 (как локально)."""
    import ctranslate2
    out = WORK / ("ct2-" + repo.split("/")[-1])
    if not (out / "model.bin").exists():
        from huggingface_hub import snapshot_download
        src = snapshot_download(repo)
        copy = [f for f in ("tokenizer.json", "preprocessor_config.json") if (Path(src) / f).exists()]
        ctranslate2.converters.TransformersConverter(src, copy_files=copy).convert(
            str(out), quantization="float16", force=True)
    return str(out)


class Nemo:
    """Та же модель, что в живом режиме (demo/asr_nemo.py), но fp32 и на CUDA:
    int8-квантование ускоряет процессор, на видеокарте оно только мешает."""
    N_FFT, WIN, HOP, N_MELS, PREEMPH, GUARD = 512, 400, 160, 80, 0.97, 2.0 ** -24

    def __init__(self, repo):
        import torch  # noqa: F401  — подгружает CUDA/cuDNN из pip-пакетов для onnxruntime
        import librosa
        import onnxruntime as ort
        from huggingface_hub import snapshot_download
        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        d = Path(snapshot_download(repo, allow_patterns=["model.onnx", "vocab.txt", "config.json"]))
        # HEURISTIC: иначе cuDNN заново перебирает алгоритмы свёртки на каждой новой длине
        # реплики, и первая фраза каждой длины идёт секунды
        prov = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}), "CPUExecutionProvider"]
        self.sess = ort.InferenceSession(str(d / "model.onnx"), providers=prov)
        self.device = self.sess.get_providers()[0]
        self.last_lang = None
        self.vocab = {}
        for line in (d / "vocab.txt").read_text(encoding="utf-8").splitlines():
            tok, _, idx = line.rpartition(" ")
            self.vocab[int(idx)] = tok
        self.blank = max(self.vocab)
        self.mel = librosa.filters.mel(sr=SR, n_fft=self.N_FFT, n_mels=self.N_MELS,
                                       fmin=0, fmax=SR / 2).astype(np.float32)
        self.window = np.hanning(self.WIN + 1)[:-1].astype(np.float32)

    def features(self, audio):
        x = np.asarray(audio, dtype=np.float32)
        x = np.concatenate([x[:1], x[1:] - self.PREEMPH * x[:-1]])
        x = np.pad(x, self.N_FFT // 2, mode="reflect")
        n = 1 + (len(x) - self.N_FFT) // self.HOP
        idx = np.arange(self.WIN)[None, :] + self.HOP * np.arange(n)[:, None]
        frames = x[idx + (self.N_FFT - self.WIN) // 2] * self.window
        spec = np.abs(np.fft.rfft(frames, n=self.N_FFT, axis=-1)) ** 2
        m = np.log(self.mel @ spec.T + self.GUARD)
        m = (m - m.mean(axis=1, keepdims=True)) / (m.std(axis=1, keepdims=True) + 1e-5)
        return m.astype(np.float32)

    def __call__(self, audio, lang=None):
        f = self.features(audio)[None]
        lp = self.sess.run(None, {"audio_signal": f, "length": np.array([f.shape[-1]], np.int64)})[0][0]
        ids, prev, out = lp.argmax(-1), -1, []
        for i in ids:
            if i != prev and i != self.blank:
                out.append(self.vocab.get(int(i), ""))
            prev = i
        return re.sub(r"\s+", " ", "".join(out).replace("▁", " ")).strip()


def load_engine(kind, model):
    if kind == "nemo":
        return Nemo(model)
    auto = kind.endswith("-auto")
    if kind.startswith("whisper-hf"):
        return Whisper(convert_hf_whisper(model), auto=auto)
    return Whisper(model, auto=auto)


def timed(engine, audio, lang):
    t0 = time.perf_counter()
    text = engine(audio, lang)
    return text, time.perf_counter() - t0


def summarize(secs):
    xs = sorted(secs)
    return {"median_s": round(st.median(xs), 3), "mean_s": round(st.mean(xs), 3),
            "p90_s": round(xs[min(len(xs) - 1, int(0.9 * len(xs)))], 3)}


def bench_engine(name, kind, model, data, turns):
    t0 = time.perf_counter()
    eng = load_engine(kind, model)
    res = {"device": eng.device, "load_s": round(time.perf_counter() - t0, 1)}
    for lang in LANGS:                                   # прогрев: первые вызовы не считаем
        eng(data["clean"][lang][-1]["audio"], lang)
    hyps = {}
    for cond in CONDITIONS:
        res[cond], hyps[cond] = {}, {}
        for lang in LANGS:
            rows = []
            for it in data[cond][lang]:
                text, sec = timed(eng, it["audio"], lang)
                rows.append({"id": it["id"], "hyp": text, "ref": it["ref"], "sec": sec,
                             "dur": len(it["audio"]) / SR, "det": eng.last_lang})
            wer, cer = corpus_rates([(r["hyp"], r["ref"]) for r in rows])
            clean = [r for r in rows if not re.search(r"\d", r["ref"])]
            wer_nd, cer_nd = corpus_rates([(r["hyp"], r["ref"]) for r in clean])
            m = {"wer": round(wer, 4), "cer": round(cer, 4),
                 "wer_no_digits": round(wer_nd, 4), "cer_no_digits": round(cer_nd, 4),
                 "n": len(rows), "n_no_digits": len(clean),
                 "audio_s_mean": round(st.mean(r["dur"] for r in rows), 2),
                 "rtf": round(sum(r["sec"] for r in rows) / sum(r["dur"] for r in rows), 4),
                 **summarize([r["sec"] for r in rows])}
            if getattr(eng, "auto", False):
                m["lang_detected_ok"] = round(sum(r["det"] == lang for r in rows) / len(rows), 3)
                m["lang_detected"] = {k: sum(r["det"] == k for r in rows) for k in {r["det"] for r in rows}}
            res[cond][lang] = m
            hyps[cond][lang] = [{"id": r["id"], "hyp": r["hyp"], "ref": r["ref"], "sec": round(r["sec"], 3),
                                 **({"det": r["det"]} if r["det"] else {})} for r in rows]
            extra = f"  язык угадан {m['lang_detected_ok']:.0%}" if "lang_detected_ok" in m else ""
            print(f"  {name:18s} {cond:5s} {lang}: WER {wer:6.1%} (без цифр {wer_nd:6.1%})  CER {cer:6.1%}  "
                  f"{m['median_s']:.3f} с/фраза{extra}", flush=True)
    secs = [timed(eng, it["audio"], it["lang"])[1] for it in turns]
    res["turn4s"] = summarize(secs) | {"n": len(secs)}
    print(f"  {name:18s} реплика {TURN_S:.0f} с: {res['turn4s']['median_s']:.3f} с "
          f"(90% — до {res['turn4s']['p90_s']:.3f} с)  [{eng.device}]", flush=True)
    del eng
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return res, hyps


def bench_detector(runs=100):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification
    base = AutoModelForSequenceClassification.from_pretrained("FacebookAI/xlm-roberta-base", num_labels=2)
    model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
                                            lora_dropout=0.1, target_modules=["query", "key", "value"]))
    model = model.cuda().eval()
    out = {}
    for n_tok in (64, 256):                             # начало звонка и полный префикс
        ids = torch.randint(5, 250000, (1, n_tok), device="cuda")
        att = torch.ones_like(ids)
        for dtype in ("fp32", "fp16"):
            ts = []
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=dtype == "fp16"):
                for i in range(runs + 10):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    model(input_ids=ids, attention_mask=att).logits.float().softmax(-1)
                    torch.cuda.synchronize()
                    if i >= 10:
                        ts.append(time.perf_counter() - t0)
            out[f"{dtype}_{n_tok}tok_ms"] = round(1000 * st.median(ts), 2)
    print("  детектор:", out, flush=True)
    return out


def own_file(path, lang, names):
    """Своя запись (wav/mp3/m4a/ogg — хоть голосовое из WhatsApp): текст и время каждой модели."""
    from faster_whisper import decode_audio
    audio = decode_audio(path, sampling_rate=SR)
    print(f"{path}: {len(audio) / SR:.1f} с, язык для Whisper: {lang}", flush=True)
    for name in names:
        kind, model = ENGINES[name]
        try:
            eng = load_engine(kind, model)
            eng(audio[:2 * SR], lang)                    # прогрев
            text, sec = timed(eng, audio, lang)
            print(f"\n{name} — {sec:.2f} с  [{eng.device}]\n  {text}", flush=True)
            del eng
            gc.collect()
        except Exception as e:
            print(f"\n{name} — ошибка: {type(e).__name__}: {e}", flush=True)


def versions():
    import importlib.metadata as md
    out = {}
    for p in ("faster-whisper", "ctranslate2", "onnxruntime-gpu", "torch", "transformers", "peft"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--turns", type=int, default=10, help="реплик по 4 с на каждый язык")
    ap.add_argument("--engines", default=",".join(ENGINES))
    ap.add_argument("--out", default="asr_gpu_bench.json")
    ap.add_argument("--file", help="своя запись вместо замера на FLEURS")
    ap.add_argument("--lang", default="kk", help="язык записи для Whisper: kk или ru")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    if args.file:
        names = args.engines.split(",") if args.engines != ",".join(ENGINES) else \
            ["nemo", "whisper-turbo", "kk-turbo"]
        return own_file(args.file, args.lang, names)

    import subprocess
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    print("GPU:", gpu, flush=True)

    clean = {lang: fleurs(lang, args.n) for lang in LANGS}
    data = {"clean": clean,
            "phone": {lang: [it | {"audio": phone_channel(it["audio"])} for it in items]
                      for lang, items in clean.items()}}
    turns = [{"lang": lang, "audio": it["audio"][:int(TURN_S * SR)]}
             for lang in LANGS for it in clean[lang][:args.turns]]
    for lang in LANGS:
        print(f"FLEURS {LANGS[lang]}: {len(clean[lang])} фраз, в среднем "
              f"{st.mean(len(i['audio']) / SR for i in clean[lang]):.1f} с", flush=True)

    report = {"gpu": gpu, "n_per_lang": args.n, "turn_s": TURN_S, "conditions": {
                  "clean": "FLEURS как есть (16 кГц, студийная запись)",
                  "phone": "8 кГц, полоса 300–3400 Гц, G.711 μ-law 8 бит, без шума"},
              "versions": versions(), "engines": {}, "hyps": {}}
    for name in args.engines.split(","):
        kind, model = ENGINES[name]
        print(f"\n== {name} ({model})", flush=True)
        try:
            res, hyps = bench_engine(name, kind, model, data, turns)
            report["engines"][name] = res
            report["hyps"][name] = hyps
        except Exception as e:                           # одна модель не должна ронять весь замер
            traceback.print_exc()
            report["engines"][name] = {"error": f"{type(e).__name__}: {e}"}
        json.dump(report, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n== детектор", flush=True)
    try:
        report["detector"] = bench_detector()
    except Exception as e:
        traceback.print_exc()
        report["detector"] = {"error": f"{type(e).__name__}: {e}"}
    json.dump(report, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n| модель | устройство | kk WER студия / телефон | ru WER студия / телефон | фраза kk/ru, с | реплика 4 с, с |")
    print("|---|---|---|---|---|---|")
    for name, r in report["engines"].items():
        if "error" in r:
            print(f"| {name} | ошибка: {r['error'][:80]} | | | | |")
            continue
        c, p = r["clean"], r["phone"]
        print(f"| {name} | {r['device']} | {c['kk']['wer']:.1%} / {p['kk']['wer']:.1%} | "
              f"{c['ru']['wer']:.1%} / {p['ru']['wer']:.1%} | "
              f"{c['kk']['median_s']:.2f} / {c['ru']['median_s']:.2f} | {r['turn4s']['median_s']:.2f} |")
    print("Сохранено →", args.out)


if __name__ == "__main__":
    main()
