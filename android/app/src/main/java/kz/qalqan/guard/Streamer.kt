package kz.qalqan.guard

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.os.Handler
import android.os.Looper
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString.Companion.toByteString
import org.json.JSONObject
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Микрофон → ноутбук. Кусочки по 40 мс (640 отсчётов 16 кГц, Int16) уходят по WebSocket
 * тем же протоколом, что «Микрофон в браузере» (demo/browser_mic.py); ответы сервера
 * (риск после каждой реплики) отдаются в [onMessage]. При обрыве связи переподключается
 * и продолжает тот же звонок (call_resume).
 */
class Streamer(
    private val url: String,
    private val audioSource: Int,
    private val number: String?,
    private val onMessage: (JSONObject) -> Unit,
) {
    @Volatile private var running = true
    @Volatile private var ws: WebSocket? = null
    @Volatile private var opened = false
    private val main = Handler(Looper.getMainLooper())
    private val client = OkHttpClient.Builder()
        .pingInterval(5, TimeUnit.SECONDS)
        .connectTimeout(5, TimeUnit.SECONDS)
        .build()

    fun start() {
        connect()
        thread(name = "qalqan-mic") { record() }
    }

    fun stop() {
        running = false
        ws?.let {
            it.send(JSONObject().put("event", "call_end").toString())
            it.close(1000, "call end")
        }
        main.removeCallbacksAndMessages(null)
        State.connected = false
    }

    private fun connect() {
        val req = try {
            Request.Builder().url(url).build()
        } catch (e: IllegalArgumentException) {
            State.status = "invalid server address: $url"
            return
        }
        ws = client.newWebSocket(req, object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                State.connected = true
                State.status = "listening to the call · connected to the laptop"
                webSocket.send(JSONObject().put("rate", SR).put("client", "android").toString())
                webSocket.send(JSONObject()
                    .put("event", if (opened) "call_resume" else "call_start")
                    .put("number", number ?: "").toString())
                opened = true
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                try {
                    onMessage(JSONObject(text))
                } catch (_: Exception) {
                }
            }

            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                State.connected = false
                if (!running) return
                State.status = "no connection to the laptop (${t.javaClass.simpleName}) — retrying…"
                main.postDelayed({ if (running) connect() }, 2000)
            }

            override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                State.connected = false
            }
        })
    }

    @SuppressLint("MissingPermission")   // RECORD_AUDIO проверяется до запуска
    private fun record() {
        val minBuf = AudioRecord.getMinBufferSize(SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
        val rec = try {
            AudioRecord(audioSource, SR, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT,
                max(minBuf, BLOCK * 2 * 8))
        } catch (e: Exception) {
            State.status = "microphone unavailable: ${e.message}"
            return
        }
        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            State.status = "microphone did not open (source $audioSource) — choose another source"
            rec.release()
            return
        }
        val buf = ShortArray(BLOCK)
        val bytes = ByteBuffer.allocate(BLOCK * 2).order(ByteOrder.LITTLE_ENDIAN)
        try {
            rec.startRecording()
            while (running) {
                val n = rec.read(buf, 0, BLOCK)
                if (n <= 0) continue
                var sum = 0.0
                bytes.clear()
                for (i in 0 until n) {
                    sum += buf[i].toDouble() * buf[i]
                    bytes.putShort(buf[i])
                }
                State.levelDb = 20 * log10(sqrt(sum / n) / 32768.0 + 1e-9)
                if (opened) ws?.send(bytes.array().toByteString(0, n * 2))
            }
        } finally {
            try { rec.stop() } catch (_: Exception) {}
            rec.release()
            State.levelDb = -120.0
        }
    }

    companion object {
        const val SR = 16000
        const val BLOCK = 640          // 40 мс
    }
}

/** Состояние для экрана приложения (служба и экран — в одном процессе). */
object State {
    @Volatile var status = "service is off"
    @Volatile var connected = false
    @Volatile var streaming = false
    @Volatile var levelDb = -120.0
    @Volatile var lastRisk = -1.0
    @Volatile var lastText = ""
    @Volatile var turns = 0
    @Volatile var alerted = false
}
