package kz.qalqan.guard

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.Context
import android.content.Intent
import android.media.AudioAttributes
import android.media.RingtoneManager
import android.media.MediaRecorder
import android.os.VibrationEffect
import android.os.Vibrator

/** Уведомления: постоянное «слушаю звонок» и громкая тревога при высоком риске. */
object Notifier {
    const val CH_LISTEN = "qalqan_listen"
    const val CH_ALERT = "qalqan_alert"
    const val ID_LISTEN = 1
    const val ID_ALERT = 2

    fun channels(ctx: Context) {
        val nm = ctx.getSystemService(NotificationManager::class.java)
        nm.createNotificationChannel(NotificationChannel(CH_LISTEN, "Qalqan is listening to the call",
            NotificationManager.IMPORTANCE_LOW).apply { setShowBadge(false) })
        nm.createNotificationChannel(NotificationChannel(CH_ALERT, "Alarm: fraud",
            NotificationManager.IMPORTANCE_HIGH).apply {
            enableVibration(true)
            vibrationPattern = longArrayOf(0, 600, 250, 600, 250, 600)
            setSound(RingtoneManager.getDefaultUri(RingtoneManager.TYPE_NOTIFICATION),
                AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_NOTIFICATION_EVENT).build())
            lockscreenVisibility = Notification.VISIBILITY_PUBLIC
        })
    }

    private fun openApp(ctx: Context) = PendingIntent.getActivity(ctx, 0,
        Intent(ctx, MainActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK),
        PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT)

    fun listening(ctx: Context, text: String): Notification =
        Notification.Builder(ctx, CH_LISTEN)
            .setSmallIcon(R.drawable.ic_stat)
            .setContentTitle("Qalqan is listening to the call")
            .setContentText(text)
            .setOngoing(true)
            .setContentIntent(openApp(ctx))
            .build()

    fun updateListening(ctx: Context, text: String) {
        ctx.getSystemService(NotificationManager::class.java).notify(ID_LISTEN, listening(ctx, text))
    }

    fun alert(ctx: Context, risk: Double, phrase: String) {
        val body = "End the call and call your bank back on its official number. " +
            "Never share SMS codes with anyone."
        val n = Notification.Builder(ctx, CH_ALERT)
            .setSmallIcon(R.drawable.ic_stat)
            .setContentTitle("High risk of fraud — ${(risk * 100).toInt()}%")
            .setContentText(body)
            .setStyle(Notification.BigTextStyle().bigText("$body\n\n\u201C$phrase\u201D"))
            .setCategory(Notification.CATEGORY_ALARM)
            .setColor(0xFFC62828.toInt())
            .setAutoCancel(true)
            .setContentIntent(openApp(ctx))
            .build()
        ctx.getSystemService(NotificationManager::class.java).notify(ID_ALERT, n)
        // вибрация отдельно: часть прошивок глушит вибрацию канала во время звонка
        ctx.getSystemService(Vibrator::class.java)?.vibrate(
            VibrationEffect.createWaveform(longArrayOf(0, 600, 250, 600, 250, 600), -1))
    }
}

/** Настройки: адрес ноутбука и источник звука микрофона. */
object Prefs {
    private const val FILE = "qalqan"
    const val DEFAULT_URL = "ws://192.168.0.100:8766"

    // Во время звонка прошивки по-разному отдают звук; VOICE_RECOGNITION чаще всего живой
    // и без шумоподавления разговора (которое вырезает голос собеседника из громкой связи).
    val SOURCES = linkedMapOf(
        "Voice recognition (recommended)" to MediaRecorder.AudioSource.VOICE_RECOGNITION,
        "Microphone" to MediaRecorder.AudioSource.MIC,
        "Camcorder" to MediaRecorder.AudioSource.CAMCORDER,
        "Unprocessed" to MediaRecorder.AudioSource.UNPROCESSED,
        "Voice communication (echo cancelling)" to MediaRecorder.AudioSource.VOICE_COMMUNICATION,
    )

    fun url(ctx: Context): String =
        ctx.getSharedPreferences(FILE, 0).getString("url", DEFAULT_URL) ?: DEFAULT_URL

    fun setUrl(ctx: Context, v: String) = ctx.getSharedPreferences(FILE, 0).edit().putString("url", v).apply()

    fun source(ctx: Context): Int =
        ctx.getSharedPreferences(FILE, 0).getInt("source", MediaRecorder.AudioSource.VOICE_RECOGNITION)

    fun setSource(ctx: Context, v: Int) = ctx.getSharedPreferences(FILE, 0).edit().putInt("source", v).apply()

}
