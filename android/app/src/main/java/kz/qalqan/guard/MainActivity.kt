package kz.qalqan.guard

import android.Manifest
import android.app.Activity
import android.content.ComponentName
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.text.InputType
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast

/**
 * Настройка за 4 шага: адрес ноутбука → разрешения → служба специальных возможностей →
 * проверка без звонка. Дальше приложение можно закрыть: служба сама включится при звонке.
 */
class MainActivity : Activity() {
    private val ui = Handler(Looper.getMainLooper())
    private lateinit var status: TextView
    private lateinit var manual: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val dp = resources.displayMetrics.density
        val pad = (16 * dp).toInt()
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad * 2, pad, pad)
        }
        fun text(s: String, size: Float = 15f, bold: Boolean = false, color: Int = 0xFF222222.toInt()) =
            TextView(this).apply {
                text = s; textSize = size; setTextColor(color)
                if (bold) typeface = Typeface.DEFAULT_BOLD
                setPadding(0, (6 * dp).toInt(), 0, (6 * dp).toInt())
            }.also { col.addView(it) }
        fun button(s: String, onClick: () -> Unit) =
            Button(this).apply { text = s; isAllCaps = false; setOnClickListener { onClick() } }
                .also { col.addView(it, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT)) }

        text("Qalqan", 28f, true, 0xFF1C2A4A.toInt())
        text("During a call it listens to the conversation (turn on speakerphone), the model on the laptop " +
            "estimates the risk, and you get a notification if the call looks like a scam.", 14f, color = 0xFF52514E.toInt())

        text("1. Laptop address", 17f, true)
        text("It is printed on the laptop by python demo/phone_server.py. The phone and the laptop must be on the same Wi-Fi.",
            13f, color = 0xFF52514E.toInt())
        val url = EditText(this).apply {
            setText(Prefs.url(this@MainActivity))
            inputType = InputType.TYPE_TEXT_VARIATION_URI
            isSingleLine = true
        }
        col.addView(url, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        button("Save address") {
            Prefs.setUrl(this, url.text.toString().trim())
            Toast.makeText(this, "Saved", Toast.LENGTH_SHORT).show()
        }

        text("2. Permissions", 17f, true)
        button("Grant permissions: microphone, phone, notifications") { askPermissions() }
        button("Allow running in the background (battery)") { openBattery() }

        text("3. Accessibility service", 17f, true)
        text("Settings → Accessibility → Downloaded apps → Qalqan → On. " +
            "If the switch is greyed out: Settings → Apps → Qalqan → ⋮ → \"Allow restricted settings\". " +
            "On OPPO also: Apps → Qalqan → Auto launch → On.",
            13f, color = 0xFF52514E.toInt())
        button("Open accessibility settings") { startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) }
        button("Open app settings") {
            startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName")))
        }

        text("Audio source", 17f, true)
        text("If the level stays below −80 dB (silence) during a call, choose another source.",
            13f, color = 0xFF52514E.toInt())
        val group = RadioGroup(this)
        val current = Prefs.source(this)
        Prefs.SOURCES.forEach { (label, value) ->
            group.addView(RadioButton(this).apply {
                text = label; id = 1000 + value; isChecked = value == current
            })
        }
        group.setOnCheckedChangeListener { _, id -> Prefs.setSource(this, id - 1000) }
        col.addView(group)

        text("4. Test without a call", 17f, true)
        manual = button("Test the connection to the laptop") { toggleManual() }

        text("Status", 17f, true)
        status = text("", 14f).apply { setTextColor(Color.BLACK) }

        setContentView(ScrollView(this).apply { addView(col) })
    }

    override fun onResume() {
        super.onResume()
        CallGuardService.instance?.registerCallState()
        tick()
    }

    override fun onPause() {
        super.onPause()
        ui.removeCallbacksAndMessages(null)
    }

    private fun tick() {
        val svc = CallGuardService.instance
        val enabled = svc != null || serviceEnabledInSettings()
        val lines = mutableListOf<String>()
        lines += "Service: " + if (svc != null) "on" else if (enabled) "starting…" else "OFF (step 3)"
        lines += "Status: ${State.status}"
        if (State.streaming) {
            lines += "Laptop connection: " + if (State.connected) "yes" else "no"
            lines += "Audio level: %.0f dB%s".format(State.levelDb, if (State.levelDb < -80) " — silence!" else "")
            if (State.lastRisk >= 0) {
                lines += "Turns: ${State.turns} · risk now: ${(State.lastRisk * 100).toInt()}%" +
                    if (State.alerted) " · ALARM" else ""
                lines += "\u201C${State.lastText.take(90)}\u201D"
            }
        }
        status.text = lines.joinToString("\n")
        manual.text = if (svc?.isStreaming == true) "Stop" else "Test the connection to the laptop"
        ui.postDelayed(::tick, 500)
    }

    private fun toggleManual() {
        val svc = CallGuardService.instance
        if (svc == null) {
            Toast.makeText(this, "Turn on the service first (step 3)", Toast.LENGTH_LONG).show()
            return
        }
        if (svc.isStreaming) svc.stopStreaming("test finished · waiting for a call")
        else svc.startStreaming("test without a call")
    }

    private fun askPermissions() {
        val want = mutableListOf(Manifest.permission.RECORD_AUDIO, Manifest.permission.READ_PHONE_STATE)
        if (Build.VERSION.SDK_INT >= 33) want += Manifest.permission.POST_NOTIFICATIONS
        val missing = want.filter { checkSelfPermission(it) != PackageManager.PERMISSION_GRANTED }
        if (missing.isEmpty()) Toast.makeText(this, "All permissions are already granted", Toast.LENGTH_SHORT).show()
        else requestPermissions(missing.toTypedArray(), 1)
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        CallGuardService.instance?.registerCallState()
    }

    @Suppress("BatteryLife")
    private fun openBattery() {
        try {
            startActivity(Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:$packageName")))
        } catch (_: Exception) {
            startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
        }
    }

    private fun serviceEnabledInSettings(): Boolean {
        val me = ComponentName(this, CallGuardService::class.java).flattenToString()
        val list = Settings.Secure.getString(contentResolver, Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES) ?: ""
        return list.split(':').any { it.equals(me, ignoreCase = true) }
    }

}
