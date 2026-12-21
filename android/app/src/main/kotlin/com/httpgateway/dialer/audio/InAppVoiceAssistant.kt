package com.httpgateway.dialer.audio

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Log
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit

/**
 * In-app SpeechRecognizer (hi-IN) -> Groq AI server endpoint -> Android TextToSpeech (hi-IN).
 * Bypasses AudioRecord/VOICE_DOWNLINK restrictions on Xiaomi HyperOS by using the standard mic
 * while speakerphone is enabled, pausing recognition while TTS speaks to avoid echo loops.
 */
object InAppVoiceAssistant {
    private const val TAG = "InAppVoiceAssistant"
    private const val BASE_URL = "https://airtelsupport.duckdns.org/calling"

    private val mainHandler = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private val http = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(25, TimeUnit.SECONDS)
        .build()

    @Volatile
    private var active = false
    private var activePhone = ""
    private var recognizer: SpeechRecognizer? = null
    private var tts: TextToSpeech? = null
    private var ttsReady = false
    private val history = JSONArray()

    fun start(context: Context, callId: String, phone: String) {
        if (active) return
        val appCtx = context.applicationContext
        active = true
        activePhone = phone
        while (history.length() > 0) history.remove(0)
        Log.i(TAG, "Starting in-app STT voice assistant for $callId ($phone)")

        mainHandler.post {
            if (!SpeechRecognizer.isRecognitionAvailable(appCtx)) {
                Log.w(TAG, "SpeechRecognizer not available on this device")
                return@post
            }
            initTts(appCtx) {
                fetchGreetingAndSpeak(appCtx)
            }
        }
    }

    fun stop() {
        if (!active) return
        active = false
        Log.i(TAG, "Stopping in-app STT voice assistant")
        mainHandler.post {
            runCatching {
                recognizer?.cancel()
                recognizer?.destroy()
            }
            recognizer = null
            runCatching {
                tts?.stop()
                tts?.shutdown()
            }
            tts = null
            ttsReady = false
        }
    }

    private fun initTts(context: Context, onReady: () -> Unit) {
        tts = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val res = tts?.setLanguage(Locale("hi", "IN"))
                if (res == TextToSpeech.LANG_MISSING_DATA || res == TextToSpeech.LANG_NOT_SUPPORTED) {
                    tts?.setLanguage(Locale("en", "IN"))
                }
                tts?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                    override fun onStart(utteranceId: String?) {}
                    override fun onDone(utteranceId: String?) {
                        if (active) mainHandler.postDelayed({ startListening(context) }, 250)
                    }
                    @Deprecated("Deprecated in Java")
                    override fun onError(utteranceId: String?) {
                        if (active) mainHandler.postDelayed({ startListening(context) }, 350)
                    }
                })
                ttsReady = true
                onReady()
            } else {
                Log.w(TAG, "TTS init failed: $status")
                startListening(context)
            }
        }
    }

    private fun fetchGreetingAndSpeak(context: Context) {
        worker.execute {
            val greeting = runCatching {
                val req = Request.Builder().url("$BASE_URL/api/public/voice-greeting").get().build()
                http.newCall(req).execute().use { resp ->
                    JSONObject(resp.body?.string().orEmpty()).optString("greeting")
                }
            }.getOrNull().orEmpty().ifBlank {
                "नमस्ते! मैं एक AI असिस्टेंट बोल रहा हूँ। क्या अभी बात करने का सही समय है?"
            }
            history.put(JSONObject().put("role", "assistant").put("content", greeting))
            mainHandler.post { speak(context, greeting) }
        }
    }

    private fun speak(context: Context, text: String) {
        if (!active) return
        stopListening()
        if (!ttsReady || tts == null) {
            startListening(context)
            return
        }
        val params = Bundle().apply { putString(TextToSpeech.Engine.KEY_PARAM_UTTERANCE_ID, "ai-${System.currentTimeMillis()}") }
        Log.i(TAG, "Speaking: $text")
        tts?.speak(text, TextToSpeech.QUEUE_FLUSH, params, "ai-${System.currentTimeMillis()}")
    }

    private fun stopListening() {
        mainHandler.post {
            runCatching { recognizer?.stopListening() }
            runCatching { recognizer?.cancel() }
        }
    }

    private fun startListening(context: Context) {
        if (!active) return
        mainHandler.post {
            runCatching {
                recognizer?.destroy()
                val sr = SpeechRecognizer.createSpeechRecognizer(context)
                recognizer = sr
                sr.setRecognitionListener(object : RecognitionListener {
                    override fun onReadyForSpeech(params: Bundle?) { Log.i(TAG, "Listening (hi-IN)...") }
                    override fun onBeginningOfSpeech() {}
                    override fun onRmsChanged(rmsdB: Float) {}
                    override fun onBufferReceived(buffer: ByteArray?) {}
                    override fun onEndOfSpeech() {}
                    override fun onError(error: Int) {
                        Log.w(TAG, "STT error=$error")
                        if (active) mainHandler.postDelayed({ startListening(context) }, 450)
                    }
                    override fun onResults(results: Bundle?) {
                        val text = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty().trim()
                        if (text.isNotBlank() && active) {
                            Log.i(TAG, "Heard: $text")
                            sendTurnToAi(context, text)
                        } else if (active) {
                            mainHandler.postDelayed({ startListening(context) }, 300)
                        }
                    }
                    override fun onPartialResults(partialResults: Bundle?) {}
                    override fun onEvent(eventType: Int, params: Bundle?) {}
                })
                val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE, "hi-IN")
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, "hi-IN")
                    putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 1)
                }
                sr.startListening(intent)
            }.onFailure {
                Log.w(TAG, "startListening failed", it)
            }
        }
    }

    private fun sendTurnToAi(context: Context, userText: String) {
        worker.execute {
            try {
                history.put(JSONObject().put("role", "user").put("content", userText))
                val body = JSONObject()
                    .put("phone", activePhone)
                    .put("text", userText)
                    .put("history", history)
                    .toString()
                    .toRequestBody("application/json".toMediaType())
                val req = Request.Builder()
                    .url("$BASE_URL/api/public/voice-turn")
                    .post(body)
                    .build()
                val reply = http.newCall(req).execute().use { resp ->
                    JSONObject(resp.body?.string().orEmpty()).optString("reply")
                }
                if (reply.isNotBlank() && active) {
                    history.put(JSONObject().put("role", "assistant").put("content", reply))
                    mainHandler.post { speak(context, reply) }
                } else if (active) {
                    mainHandler.postDelayed({ startListening(context) }, 300)
                }
            } catch (e: Exception) {
                Log.w(TAG, "sendTurnToAi failed", e)
                if (active) mainHandler.postDelayed({ startListening(context) }, 500)
            }
        }
    }
}

