# Qalqan on the phone

A call on the phone → the app starts by itself and streams the audio to the laptop →
the model on the laptop re-estimates the risk after every phrase → when the risk crosses
the threshold, the phone shows a notification: "High risk of fraud".

**Why it works this way.** Since Android 10, ordinary apps get silence instead of
microphone audio while a call is in progress. An accessibility service is the exception —
this is how call-recorder apps work. So Qalqan runs as an accessibility service; it does not
read the screen. The other person's voice is captured through the speakerphone, so **turn
speakerphone on**. On an iPhone this is not possible at all.

## Laptop

```bash
python demo/phone_server.py
```

The server prints an address such as `ws://192.168.0.206:8766`. Windows may ask whether
Python may access the network — allow it for private networks. The phone and the laptop
must be on the same Wi-Fi (or the laptop connected to the phone's hotspot).

## Phone (tested on an OPPO A78 5G and the Android 17 emulator)

1. Install `Qalqan.apk` (allow installing from unknown sources).
2. Open Qalqan → enter the laptop address → "Save address".
3. "Grant permissions" — microphone, phone, notifications; then "Allow running in the background".
4. Turn on the service: Settings → Additional settings → Accessibility → Downloaded apps →
   Qalqan → On. If the switch is greyed out: Settings → Apps → Qalqan → ⋮ → "Allow restricted
   settings", then try again. On OPPO also: Apps → Qalqan → Auto launch → On.
5. "Test the connection to the laptop" — say something: turns appear on the laptop.
6. A real call: answer it and **turn on speakerphone**. The audio level in the app should move.
   If it shows "silence" (below −80 dB), choose another "Audio source" and call again.

## Build

```bash
cd android
./gradlew assembleDebug        # → app/build/outputs/apk/debug/app-debug.apk
```

Requires Android Studio (its JDK in `jbr/`) and the Android SDK; the SDK path goes into
`local.properties` (`sdk.dir=C:/Users/<you>/AppData/Local/Android/Sdk`).

## Protocol

The phone talks to `demo/phone_server.py` over a WebSocket: `{"rate": 16000, "client": "android"}`,
`{"event": "call_start"}`, binary 16-bit PCM chunks of 40 ms, `{"event": "call_end"}`. After every
turn the server sends back `{"type": "turn", "text", "risk", "alert", "threshold", "flags", "latency_s"}`;
the first message with `alert: true` triggers the notification. If the connection drops mid-call,
the app reconnects and continues the same call (`call_resume`).
