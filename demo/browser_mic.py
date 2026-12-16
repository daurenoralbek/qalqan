"""
Қалқан — микрофон в браузере для приложения, запущенного на другой машине
(Colab, сервер с GPU).

На ноутбуке живой режим берёт звук с микрофона напрямую (live.MicSource).
Если приложение работает в облаке, микрофона у сервера нет: звук нужно взять
в браузере пользователя и доставить на сервер. Здесь две половины:

  * widget_html() — маленький HTML-виджет для страницы: getUserMedia →
    Int16-кусочки по ~64 мс → WebSocket;
  * Hub — WebSocket-сервер в процессе Streamlit (отдельный поток). Принимает
    звук, приводит его к 16 кГц и складывает в очередь; BrowserMicSource
    отдаёт её живому конвейеру (live.LiveSession) так же, как MicSource —
    микрофон ноутбука. VAD, распознавание и детектор не меняются.

Страница Streamlit и приёмник звука слушают разные порты (8501 и 8765):
у Streamlit нет своего канала для непрерывного звука. В Colab оба порта
открываются наружу туннелями (см. colab/).

Звук не сохраняется: он живёт в очереди, пока его не разберёт конвейер.
"""

import asyncio
import json
import os
import queue
import threading
import time

import numpy as np

SR = 16000
PORT = int(os.environ.get("QALQAN_AUDIO_PORT", "8765"))
# адрес, по которому браузер достучится до приёмника: в Colab — wss://….trycloudflare.com
WS_URL = os.environ.get("QALQAN_AUDIO_WS", f"ws://localhost:{PORT}")


class Hub:
    """Приёмник звука из браузера. Один на процесс; держит одно соединение —
    новая вкладка вытесняет старую, чтобы два микрофона не смешались."""

    def __init__(self, port: int = PORT):
        self.port = port
        self.q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=int(30 * SR / 1024))   # ~30 с запаса
        self.listening = False              # пока сессия не запущена, звук выбрасываем
        self.connected = False
        self.rate = None                    # частота микрофона в браузере
        self.rtt_s = None                   # сеть туда-обратно (ping/pong WebSocket)
        self.last_audio = 0.0
        self.error = None
        self.events: "queue.Queue[dict]" = queue.Queue()   # управляющие сообщения клиента (телефон)
        self.client = None                  # "browser" / "android" — кто подключён
        self._ws = None
        self._loop = None
        self._ready = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="qalqan-audio-hub").start()
        self._ready.wait(5)

    # ── сервер ──────────────────────────────────────────────────────────
    def _run(self):
        try:
            asyncio.run(self._serve())
        except Exception as e:              # noqa: BLE001 — показать на странице
            self.error = f"{type(e).__name__}: {e}"
            self._ready.set()

    async def _serve(self):
        from websockets.asyncio.server import serve
        async with serve(self._handler, "0.0.0.0", self.port, ping_interval=2, ping_timeout=20,
                         max_size=2 ** 20):
            self._loop = asyncio.get_running_loop()
            self._ready.set()
            await asyncio.Future()

    async def _handler(self, ws):
        if self._ws is not None:            # новая вкладка вытесняет старую
            await self._ws.close(code=4000, reason="открыта другая вкладка")
        self._ws, self.connected = ws, True
        resampler, rate = None, SR
        try:
            async for msg in ws:
                if isinstance(msg, str):
                    m = json.loads(msg)
                    if "rate" in m:                       # {"rate": 48000} — первым сообщением
                        rate = int(m["rate"])
                        self.rate = rate
                        resampler = _Resampler(rate) if rate != SR else None
                        self.client = m.get("client", "browser")
                    if "event" in m:                      # телефон: call_start / call_end
                        if m["event"] == "call_start":    # копить звук сразу: сессия на сервере
                            while not self.q.empty():     # стартует ~2 с, начало звонка не теряем
                                self.q.get_nowait()
                            self.listening = True
                        elif m["event"] == "call_resume":  # переподключился посреди звонка
                            self.listening = True
                        self.events.put(m)
                    continue
                x = np.frombuffer(msg, dtype="<i2").astype(np.float32) / 32768.0
                if resampler is not None:
                    x = resampler(x)
                self.last_audio = time.time()
                self.rtt_s = ws.latency or self.rtt_s
                if self.listening and len(x):
                    try:
                        self.q.put_nowait(x)
                    except queue.Full:                    # конвейер не успевает — старое выбрасываем
                        self.q.get_nowait()
                        self.q.put_nowait(x)
        finally:
            if self._ws is ws:
                self._ws, self.connected = None, False
                self.events.put({"event": "disconnected"})

    def send(self, obj: dict) -> bool:
        """Отправить подключённому клиенту JSON (риск, тревога) — из любого потока."""
        ws, loop = self._ws, self._loop
        if ws is None or loop is None:
            return False
        asyncio.run_coroutine_threadsafe(ws.send(json.dumps(obj, ensure_ascii=False)), loop)
        return True

    # ── для страницы ────────────────────────────────────────────────────
    def status(self) -> dict:
        return {"connected": self.connected, "rate": self.rate, "rtt_s": self.rtt_s,
                "audio_age_s": time.time() - self.last_audio if self.last_audio else None,
                "error": self.error}


class _Resampler:
    """Потоковый пересчёт частоты (libswresample через PyAV): без щелчков на стыках кусков."""

    def __init__(self, rate: int):
        import av
        self.av, self.rate = av, rate
        self.res = av.AudioResampler(format="flt", layout="mono", rate=SR)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        fr = self.av.AudioFrame.from_ndarray(x.reshape(1, -1), format="flt", layout="mono")
        fr.sample_rate = self.rate
        out = [f.to_ndarray().reshape(-1) for f in self.res.resample(fr)]
        return np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)


class BrowserMicSource:
    """Источник для live.LiveSession: звук из браузера в реальном времени."""
    realtime = True
    GAP_S = 1.0          # звук перестал приходить (вкладку закрыли, сеть) — считаем это тишиной

    def __init__(self, hub: Hub, keep_buffered: bool = False):
        self.hub, self.keep_buffered = hub, keep_buffered

    def blocks(self, stop: threading.Event):
        while not self.keep_buffered and not self.hub.q.empty():   # старый звук до «Старта» не нужен
            self.hub.q.get_nowait()
        self.hub.listening = True
        try:
            while not stop.is_set():
                try:
                    yield self.hub.q.get(timeout=self.GAP_S)
                except queue.Empty:
                    # тишина закрывает начатую реплику, иначе она повиснет до следующего звука
                    yield np.zeros(int(self.GAP_S * SR), np.float32)
        finally:
            self.hub.listening = False


def widget_html(ws_url: str = WS_URL) -> str:
    """Кнопка «Включить микрофон», индикатор уровня и отправка звука на сервер."""
    return _WIDGET.replace("__WS_URL__", json.dumps(ws_url))


_WIDGET = """
<style>body{margin:0;overflow:hidden;font-family:'Source Sans Pro',sans-serif;font-size:14px;color:#31333f}</style>
<div id="w" data-loaded="">
  <button id="b" style="padding:5px 12px;border-radius:8px;border:1px solid #c9c8c2;background:#fff;
          cursor:pointer;font-size:14px;white-space:nowrap">🎙 Включить микрофон</button>
  <div style="margin-top:8px;height:6px;background:#e9e8e4;border-radius:3px;overflow:hidden">
    <div id="lv" style="height:6px;width:0;background:#2a78d6"></div></div>
  <div id="s" style="margin-top:4px;color:#52514e;font-size:12px;white-space:nowrap;overflow:hidden;
       text-overflow:ellipsis">выключен</div>
</div>
<script>
const WS_URL = __WS_URL__;
const $ = id => document.getElementById(id);
$("w").dataset.loaded = String(Date.now());
let ctx = null, ws = null, stream = null, node = null, src = null, sent = 0;
const say = t => { $("s").textContent = t; };

async function start() {
  try {
    stream = await navigator.mediaDevices.getUserMedia({audio: {channelCount: 1,
      echoCancellation: false, noiseSuppression: false, autoGainControl: true}});
  } catch (e) { say("нет доступа к микрофону: " + e.name); return; }
  try { ctx = new AudioContext({sampleRate: 16000}); src = ctx.createMediaStreamSource(stream); }
  catch (e) { if (ctx) ctx.close(); ctx = new AudioContext(); src = ctx.createMediaStreamSource(stream); }
  ws = new WebSocket(WS_URL);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { ws.send(JSON.stringify({rate: ctx.sampleRate})); say("передаю звук на сервер"); };
  ws.onclose = e => { say(e.code === 4000 ? "открыта другая вкладка" : "соединение закрыто"); stop(false); };
  ws.onerror = () => say("сервер звука недоступен");
  node = ctx.createScriptProcessor(1024, 1, 1);
  node.onaudioprocess = e => {
    const x = e.inputBuffer.getChannelData(0);
    let s = 0; const b = new Int16Array(x.length);
    for (let i = 0; i < x.length; i++) { const v = Math.max(-1, Math.min(1, x[i])); b[i] = v * 32767; s += v * v; }
    const db = 10 * Math.log10(s / x.length + 1e-12);
    $("lv").style.width = Math.max(0, Math.min(100, (db + 70) * 100 / 60)) + "%";
    if (ws && ws.readyState === 1 && ws.bufferedAmount < 1 << 20) { ws.send(b.buffer); sent++; }
  };
  src.connect(node); node.connect(ctx.destination);   // выход — нули, эха нет
  $("b").textContent = "■ Выключить микрофон";
}

function stop(closeWs = true) {
  if (node) node.disconnect(); if (src) src.disconnect();
  if (stream) stream.getTracks().forEach(t => t.stop());
  if (ctx) ctx.close();
  if (closeWs && ws) ws.close();
  node = src = stream = ctx = null; if (closeWs) ws = null;
  $("lv").style.width = "0"; $("b").textContent = "🎙 Включить микрофон";
  if (closeWs) say("выключен");
}

$("b").onclick = () => (ctx ? stop() : start());
</script>
"""
