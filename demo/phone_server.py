"""
Қалқан — сервер для телефона: звонок на телефоне → модель на ноутбуке → уведомление на телефон.

Телефон (приложение android/) замечает звонок, слушает микрофон и шлёт звук сюда
по WebSocket — тем же протоколом, что «Микрофон в браузере» (browser_mic.Hub).
Здесь звук идёт через живой конвейер (VAD → распознавание → детектор), и после
каждой реплики телефону уходит риск; когда риск впервые переходит порог —
сообщение с alert=true, и телефон показывает уведомление.

    python demo/phone_server.py                # порт 8766, NVIDIA kk+ru
    python demo/phone_server.py --asr large-v3-turbo --lang ru

Телефон и ноутбук — в одной сети Wi-Fi (или ноутбук раздаёт точку доступа).
Windows при первом запуске спросит, разрешить ли Python доступ к сети, — разрешите
для частных сетей. Звук не сохраняется; расшифровка — только в demo/live_logs.

Протокол (поверх browser_mic): телефон → {"rate": 16000, "client": "android"},
{"event": "call_start", "number": "..."}, двоичные кусочки Int16, {"event": "call_end"};
сервер → {"type": "turn", "i", "text", "risk", "alert", "threshold", "flags", "latency_s"}.
"""

import argparse
import os
import queue
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

import torch  # noqa: E402

import browser_mic as BM  # noqa: E402
import detector as D  # noqa: E402
import live as L  # noqa: E402
import redflags  # noqa: E402

LOGS = HERE / "live_logs"


def local_ips():
    """Адреса ноутбука в локальной сети — какой из них вписать в приложение."""
    ips = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    try:                                          # адрес, через который ноутбук выходит в сеть
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--asr", default="nemo", help="nemo (kk+ru) или модель Whisper")
    ap.add_argument("--lang", default=None, help="только для Whisper: ru / kk")
    ap.add_argument("--min-silence-ms", type=int, default=400)
    ap.add_argument("--model-dir", default=None)
    args = ap.parse_args()

    cur = HERE.parent / "models" / "v31" / "xlmr-lora-s42"
    model_dir = args.model_dir or os.environ.get("QALQAN_MODEL_DIR", str(cur))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(4)
    print("загружаю детектор и распознавание…", flush=True)
    model, tok, meta = D.load_trained(model_dir, device=device)
    enc, acc = D.PrefixEncoder(tok, meta["max_len"]), meta["accumulator"]
    th = float(acc["threshold"])

    @torch.inference_mode()
    def score(turns):
        x = torch.tensor([enc.prefixes(turns)[-1]], device=device)
        return float(torch.softmax(model(input_ids=x, attention_mask=torch.ones_like(x)).logits.float(), -1)[0, 1])

    score([{"speaker": "caller", "text": "Алло"}])                    # прогрев
    asr = L.make_asr(args.asr, threads=4)
    asr(np.zeros(L.SR, np.float32), args.lang or "ru", None)

    hub = BM.Hub(port=args.port)
    if hub.error:
        sys.exit(f"не удалось открыть порт {args.port}: {hub.error}")
    print(f"\nготово · детектор {Path(model_dir).name} на {device} · распознавание {args.asr} · порог {th:.2f}")
    print("впишите в приложение на телефоне один из адресов:")
    for ip in local_ips():
        print(f"    ws://{ip}:{args.port}")
    print("жду звонка…\n", flush=True)

    LOGS.mkdir(exist_ok=True)
    session, shown, alerted = None, 0, False
    lost_at = None              # телефон отключился посреди звонка: ждём переподключения
    GRACE_S = 10.0

    def stop_session(reason):
        nonlocal session
        if session is None:
            return
        session.stop()
        turns = session.snapshot()["turns"]
        lat = L.latency_summary(turns)
        print(f"── звонок окончен ({reason}): {len(turns)} реплик, тревога: {'да' if alerted else 'нет'}"
              + (f", задержка медиана {lat['median_s']:.1f} с" if lat else "") + "\n", flush=True)
        session = None

    while True:
        try:
            ev = hub.events.get(timeout=0.2)
        except queue.Empty:
            ev = None
        if ev:
            kind = ev.get("event")
            if kind == "call_start":
                stop_session("новый звонок")
                lost_at = None
                print(f"── звонок начался {ev.get('number') or ''} ({hub.client}, {hub.rate} Гц)", flush=True)
                session = L.LiveSession(
                    BM.BrowserMicSource(hub, keep_buffered=True), asr, score_fn=score,
                    accumulate=lambda p: D.accumulate(p, acc["mode"], acc["a"]),
                    rules=redflags.RuleBaseline(threshold=0.6), language=args.lang,
                    segmenter=L.Segmenter(min_silence_ms=args.min_silence_ms),
                    log_path=LOGS / time.strftime("phone_%Y%m%d_%H%M%S.jsonl")).start()
                shown, alerted = 0, False
            elif kind == "call_resume" and session is not None:
                lost_at = None
                print("   телефон переподключился, звонок продолжается", flush=True)
            elif kind == "call_end":
                stop_session("конец звонка")
                lost_at = None
            elif kind == "disconnected" and session is not None:
                lost_at = time.time()
                print(f"   связь с телефоном потеряна — жду переподключения {GRACE_S:.0f} с", flush=True)
        if lost_at is not None and time.time() - lost_at > GRACE_S:
            stop_session("телефон не вернулся")
            lost_at = None

        if session is not None:
            snap = session.snapshot()
            if snap["error"]:
                print("ОШИБКА:", snap["error"], flush=True)
            for t in snap["turns"][shown:]:
                alert = (not alerted) and t.risk >= th
                alerted = alerted or alert
                hub.send({"type": "turn", "i": t.idx + 1, "text": t.text, "risk": round(t.risk, 3),
                          "alert": alert, "threshold": round(th, 3), "flags": t.flags,
                          "latency_s": round(t.latency_s, 2), "t": round(t.end_s, 1)})
                mark = "  <- ТРЕВОГА отправлена на телефон" if alert else ""
                print(f"{t.idx + 1:3d} [{t.end_s:5.1f} с] риск {t.risk:4.0%} · через {t.latency_s:.1f} с | "
                      f"{t.text[:80]}{mark}", flush=True)
            shown = len(snap["turns"])


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
