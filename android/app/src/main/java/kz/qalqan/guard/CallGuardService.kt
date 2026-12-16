package kz.qalqan.guard

import android.Manifest
import android.accessibilityservice.AccessibilityService
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.telephony.PhoneStateListener
import android.telephony.TelephonyCallback
import android.telephony.TelephonyManager
import android.view.accessibility.AccessibilityEvent

/**
 * Служба специальных возможностей Қалқан. Экран она не читает: Android разрешает
 * такой службе слушать микрофон во время звонка, а обычному приложению — нет.
 * Звонок начался (трубку сняли) → поток звука на ноутбук; звонок окончен → стоп.
 */
class CallGuardService : AccessibilityService() {
    private var tm: TelephonyManager? = null
    private var callback: Any? = null
    private var streamer: Streamer? = null

    override fun onServiceConnected() {
        instance = this
        Notifier.channels(this)
        State.status = "waiting for a call"
        registerCallState()
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {}
    override fun onInterrupt() {}

    override fun onDestroy() {
        stopStreaming("service is off")
        unregisterCallState()
        instance = null
        State.status = "service is off"
        super.onDestroy()
    }

    /** Экран приложения перезапускает слежение после выдачи разрешения «Телефон». */
    fun registerCallState() {
        if (callback != null) return
        if (checkSelfPermission(Manifest.permission.READ_PHONE_STATE) != PackageManager.PERMISSION_GRANTED) {
            State.status = "no Phone permission — open Qalqan and grant permissions"
            return
        }
        val t = getSystemService(TelephonyManager::class.java) ?: return
        tm = t
        if (Build.VERSION.SDK_INT >= 31) {
            val cb = object : TelephonyCallback(), TelephonyCallback.CallStateListener {
                override fun onCallStateChanged(state: Int) = onCall(state, null)
            }
            t.registerTelephonyCallback(mainExecutor, cb)
            callback = cb
        } else {
            @Suppress("DEPRECATION")
            val l = object : PhoneStateListener() {
                @Deprecated("API < 31")
                override fun onCallStateChanged(state: Int, phoneNumber: String?) = onCall(state, phoneNumber)
            }
            @Suppress("DEPRECATION")
            t.listen(l, PhoneStateListener.LISTEN_CALL_STATE)
            callback = l
        }
        State.status = "waiting for a call"
    }

    private fun unregisterCallState() {
        val t = tm ?: return
        val c = callback ?: return
        if (Build.VERSION.SDK_INT >= 31 && c is TelephonyCallback) t.unregisterTelephonyCallback(c)
        @Suppress("DEPRECATION")
        if (c is PhoneStateListener) t.listen(c, PhoneStateListener.LISTEN_NONE)
        callback = null
    }

    private fun onCall(state: Int, number: String?) {
        when (state) {
            TelephonyManager.CALL_STATE_RINGING -> State.status = "incoming call — will start when you answer"
            TelephonyManager.CALL_STATE_OFFHOOK -> startStreaming(number)
            TelephonyManager.CALL_STATE_IDLE -> stopStreaming("call ended · waiting for a call")
        }
    }

    fun startStreaming(number: String?) {
        if (streamer != null) return
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            State.status = "no Microphone permission"
            return
        }
        State.streaming = true
        State.turns = 0
        State.lastRisk = -1.0
        State.lastText = ""
        State.alerted = false
        State.status = "connecting to the laptop…"
        try {   // постоянное уведомление; на части прошивок без него микрофон в фоне молчит
            val n = Notifier.listening(this, "connecting to the laptop…")
            if (Build.VERSION.SDK_INT >= 29) {
                startForeground(Notifier.ID_LISTEN, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE)
            } else {
                startForeground(Notifier.ID_LISTEN, n)
            }
        } catch (_: Exception) {
            Notifier.updateListening(this, "connecting to the laptop…")
        }
        streamer = Streamer(Prefs.url(this), Prefs.source(this), number, ::onServerMessage).also { it.start() }
    }

    fun stopStreaming(status: String) {
        val s = streamer ?: return
        s.stop()
        streamer = null
        State.streaming = false
        State.status = status
        try {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } catch (_: Exception) {
        }
        getSystemService(android.app.NotificationManager::class.java).cancel(Notifier.ID_LISTEN)
    }

    val isStreaming get() = streamer != null

    private fun onServerMessage(m: org.json.JSONObject) {
        if (m.optString("type") != "turn") return
        val risk = m.optDouble("risk", 0.0)
        val text = m.optString("text")
        State.lastRisk = risk
        State.lastText = text
        State.turns = m.optInt("i", State.turns + 1)
        Notifier.updateListening(this, "Risk ${(risk * 100).toInt()}% · turn ${State.turns}")
        if (m.optBoolean("alert") && !State.alerted) {
            State.alerted = true
            Notifier.alert(this, risk, text)
        }
    }

    companion object {
        @Volatile var instance: CallGuardService? = null
    }
}
