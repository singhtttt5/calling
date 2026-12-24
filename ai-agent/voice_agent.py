"""Hindi/Hinglish AI Voice Agent WebSocket bridge for OpenLine."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
import wave
from io import BytesIO
from pathlib import Path
from typing import Any

import av
import edge_tts
import httpx
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel
from piper import PiperVoice
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("voice-agent")

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")
GROQ_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3")
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "tiny")
PIPER_MODELS_DIR = Path(os.getenv("PIPER_MODELS_DIR", "/home/user/Downloads/calling/ai-agent/models/piper"))
CONFIG_FILE = Path(os.getenv("AGENT_CONFIG_FILE", "/home/user/Downloads/calling/ai-agent/data/agent_config.json"))
RECORDINGS_DIR = Path(os.getenv("RECORDINGS_DIR", "/home/user/Downloads/calling/dashboard/data/recordings"))
DEFAULT_VOICE = os.getenv("PIPER_VOICE", "edge:hi-IN-SwaraNeural")
DASHBOARD_INTERNAL_URL = os.getenv("DASHBOARD_INTERNAL_URL", "http://127.0.0.1:8788")

EDGE_VOICES = [
    "edge:hi-IN-SwaraNeural",
    "edge:hi-IN-MadhurNeural",
    "edge:en-IN-NeerjaNeural",
    "edge:en-IN-PrabhatNeural",
]

DEFAULT_SYSTEM_PROMPT = (
    "आप एक विनम्र और मददगार एआई (AI) वॉयस असिस्टेंट हैं। "
    "हमेशा स्पष्ट रखें कि आप एक एआई असिस्टेंट हैं। "
    "ग्राहक से स्वाभाविक हिंदी या हिंग्लिश में छोटे, स्पष्ट और विनम्र वाक्यों में बात करें (1-2 वाक्य प्रति उत्तर)। "
    "यदि ग्राहक कॉल बंद करने या दोबारा कॉल न करने को कहे, तो विनम्रता से माफ़ी मांगें और कॉल समाप्त करें।"
)

DEFAULT_GREETING = "नमस्ते! मैं एक एआई (AI) असिस्टेंट बोल रहा हूँ। क्या अभी आपसे बात करने का सही समय है?"

OPT_OUT_PATTERNS = [
    r"\bdo not call\b",
    r"\bdon'?t call\b",
    r"\bstop calling\b",
    r"\bunsubscribe\b",
    r"\bremove my number\b",
    r"कॉल मत",
    r"दोबारा कॉल",
    r"बंद करो",
    r"नंबर हटाओ",
]

app = FastAPI(title="OpenLine Hindi AI Voice Agent")

_whisper_model: WhisperModel | None = None
_piper_voices: dict[str, PiperVoice] = {}
_agent_config: dict[str, Any] = {
    "system_prompt": DEFAULT_SYSTEM_PROMPT,
    "greeting": DEFAULT_GREETING,
    "voice": DEFAULT_VOICE,
    "ollama_model": OLLAMA_MODEL,
    "llm_provider": "groq" if GROQ_API_KEY else "ollama",
    "groq_api_key": GROQ_API_KEY,
    "groq_model": GROQ_MODEL,
    "stt_provider": "groq" if GROQ_API_KEY else "local",
    "vad_rms_threshold": 450,
    "silence_ms": 500,
    "ai_disclosure": True,
    "ivr_press_1_mode": True,
    "interested_ack": "धन्यवाद! आपका नंबर हमारी रुचि वाली सूची में सेव कर लिया गया है। हमारी टीम जल्द ही आपसे संपर्क करेगी। नमस्ते।",
    "no_response_timeout_sec": 30,
    "no_response_bye": "कोई जवाब नहीं मिला। आपका समय देने के लिए धन्यवाद! नमस्ते।",
}


def load_persisted_config() -> None:
    if not CONFIG_FILE.exists():
        return
    try:
        saved = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
        if isinstance(saved, dict):
            for k, v in saved.items():
                if k in _agent_config and v is not None:
                    if k == "groq_api_key" and not str(v).strip():
                        continue
                    _agent_config[k] = v
            logger.info("Loaded persisted agent config from %s", CONFIG_FILE)
    except Exception as exc:
        logger.warning("Failed to load persisted config: %s", exc)


def save_persisted_config() -> None:
    try:
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(_agent_config, ensure_ascii=False, indent=2), encoding="utf-8")
        os.chmod(CONFIG_FILE, 0o600)
    except Exception as exc:
        logger.warning("Failed to save persisted config: %s", exc)


@app.on_event("startup")
async def preload_models() -> None:
    load_persisted_config()
    await asyncio.to_thread(get_whisper)


def get_whisper() -> WhisperModel:
    global _whisper_model
    if _whisper_model is None:
        logger.info("Loading faster-whisper model=%s on CPU int8...", WHISPER_MODEL_NAME)
        _whisper_model = WhisperModel(WHISPER_MODEL_NAME, device="cpu", compute_type="int8", cpu_threads=4)
    return _whisper_model


def get_piper(voice_name: str | None = None) -> PiperVoice:
    name = voice_name or _agent_config["voice"]
    if name not in _piper_voices:
        model_path = PIPER_MODELS_DIR / name
        if not model_path.exists():
            model_path = PIPER_MODELS_DIR / DEFAULT_VOICE
            name = DEFAULT_VOICE
        logger.info("Loading Piper voice %s...", model_path)
        _piper_voices[name] = PiperVoice.load(str(model_path))
    return _piper_voices[name]


def resample_pcm16(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or len(samples) == 0:
        return samples
    duration = len(samples) / src_rate
    target_len = max(1, int(round(duration * dst_rate)))
    x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    resampled = np.interp(x_new, x_old, samples.astype(np.float32))
    return np.clip(resampled, -32768, 32767).astype(np.int16)


def synthesize_piper_pcm16(text: str, voice_name: str | None = None) -> bytes:
    fallback = "hi_IN-rohan-medium.onnx"
    name = voice_name if (voice_name and not voice_name.startswith("edge:")) else fallback
    voice = get_piper(name)
    buf = BytesIO()
    with wave.open(buf, "wb") as wav_file:
        voice.synthesize_wav(text, wav_file)
    buf.seek(0)
    with wave.open(buf, "rb") as wav_read:
        src_rate = wav_read.getframerate()
        raw = wav_read.readframes(wav_read.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16)
    pcm16_16k = resample_pcm16(samples, src_rate, 16000)
    return pcm16_16k.tobytes()


async def synthesize_hindi_pcm16(text: str, voice_name: str | None = None) -> bytes:
    selected = voice_name or _agent_config["voice"]
    if selected.startswith("edge:"):
        edge_name = selected.split(":", 1)[1]
        try:
            communicate = edge_tts.Communicate(text, edge_name)
            mp3_buf = BytesIO()
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    mp3_buf.write(chunk["data"])
            mp3_buf.seek(0)
            resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
            pcm_chunks: list[bytes] = []
            with av.open(mp3_buf, format="mp3") as container:
                for frame in container.decode(audio=0):
                    for out_frame in resampler.resample(frame):
                        pcm_chunks.append(out_frame.to_ndarray().tobytes())
            for out_frame in resampler.resample(None):
                pcm_chunks.append(out_frame.to_ndarray().tobytes())
            pcm = b"".join(pcm_chunks)
            if pcm:
                arr = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) * 0.72
                return np.clip(arr, -24000, 24000).astype(np.int16).tobytes()
        except Exception as exc:
            logger.warning("edge-tts failed (%s), falling back to Piper", exc)
    return await asyncio.to_thread(synthesize_piper_pcm16, text, selected)


def transcribe_pcm16(pcm_bytes: bytes) -> str:
    if len(pcm_bytes) < 3200:
        return ""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    model = get_whisper()
    segments, _ = model.transcribe(
        samples,
        language="hi",
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
    )
    return " ".join(seg.text.strip() for seg in segments).strip()


async def transcribe_groq_pcm16(pcm_bytes: bytes) -> str:
    api_key = (_agent_config.get("groq_api_key") or "").strip()
    if not api_key or len(pcm_bytes) < 3200:
        return ""
    # Normalize quiet/unclear caller audio before sending to Whisper
    arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) else 0.0
    if 100.0 < peak < 26000.0:
        arr = np.clip(arr * min(24000.0 / peak, 6.0), -32767, 32767)
    norm_bytes = arr.astype(np.int16).tobytes()
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(norm_bytes)
    buf.seek(0)
    stt_model = os.getenv("GROQ_STT_MODEL", GROQ_STT_MODEL) or "whisper-large-v3"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": ("audio.wav", buf.getvalue(), "audio/wav")},
                data={
                    "model": stt_model,
                    "language": "hi",
                    "temperature": "0",
                },
            )
            resp.raise_for_status()
            return resp.json().get("text", "").strip()
    except Exception as exc:
        logger.warning("Groq STT failed (%s), falling back to local Whisper", exc)
        return await asyncio.to_thread(transcribe_pcm16, pcm_bytes)


def detect_opt_out(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pat, lowered) for pat in OPT_OUT_PATTERNS)


def detect_interested_speech(text: str) -> bool:
    lowered = text.lower().strip()
    patterns = [r"\b1\b", r"\bone\b", r"\binterested\b", r"\byes\b", r"\bha+n?\b", r"एक", r"हाँ", r"हां", r"जी", r"रुचि", r"लगवाना"]
    return any(re.search(pat, lowered) for pat in patterns)


def _goertzel_power(samples: np.ndarray, freq: float, sample_rate: int = 16000) -> float:
    n = len(samples)
    if n == 0:
        return 0.0
    k = int(0.5 + (n * freq) / sample_rate)
    w = (2.0 * np.pi * k) / n
    coeff = 2.0 * np.cos(w)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in samples:
        s = float(x) + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    return s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2


def is_dtmf_digit_1(pcm_bytes: bytes, sample_rate: int = 16000) -> bool:
    """Detect DTMF '1' (697 Hz + 1209 Hz) using Goertzel algorithm on s16le PCM."""
    if len(pcm_bytes) < 640:
        return False
    arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32)
    energy = float(np.sum(arr * arr))
    if energy < 1e7:
        return False
    low_freqs = [697.0, 770.0, 852.0, 941.0]
    high_freqs = [1209.0, 1336.0, 1477.0, 1633.0]
    low_p = [_goertzel_power(arr, f, sample_rate) for f in low_freqs]
    high_p = [_goertzel_power(arr, f, sample_rate) for f in high_freqs]
    if max(low_p) <= 0 or max(high_p) <= 0:
        return False
    # Digit '1' is row 0 (697 Hz) and col 0 (1209 Hz)
    is_row0 = low_p[0] == max(low_p)
    is_col0 = high_p[0] == max(high_p)
    tone_ratio = (low_p[0] + high_p[0]) / (sum(low_p) + sum(high_p) + 1e-6)
    return is_row0 and is_col0 and tone_ratio > 0.62


async def generate_reply(history: list[dict[str, str]], system_prompt: str, model_name: str) -> str:
    messages = [{"role": "system", "content": system_prompt}, *history[-10:]]
    groq_key = (_agent_config.get("groq_api_key") or "").strip()
    if _agent_config.get("llm_provider") == "groq" and groq_key:
        try:
            model_id = (_agent_config.get("groq_model") or GROQ_MODEL).strip()
            if model_id in {"llama-3.3-70b-versatile", "llama-3.1-8b-instant", ""}:
                model_id = "qwen/qwen3.8-27b"
            req_body: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": 0.5,
                "max_tokens": 300,
            }
            if "gpt-oss" in model_id:
                req_body["reasoning_effort"] = "low"
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq_key}"},
                    json=req_body,
                )
                resp.raise_for_status()
                content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                if content:
                    return content
                logger.warning("Groq LLM returned empty content for model=%s, falling back", model_id)
        except Exception as exc:
            logger.warning("Groq LLM failed (%s), falling back to Ollama", exc)
    try:
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(
                f"{OLLAMA_URL}/api/chat",
                json={
                    "model": model_name,
                    "messages": messages,
                    "stream": False,
                    "keep_alive": "30m",
                    "options": {"temperature": 0.5, "num_predict": 60},
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("message", {}).get("content", "").strip()
    except Exception as exc:
        logger.error("Ollama chat failed: %s", exc)
        return "क्षमा करें, अभी तकनीकी समस्या आ रही है। कृपया थोड़ी देर बाद बात करें।"


class ConfigUpdate(BaseModel):
    system_prompt: str | None = None
    greeting: str | None = None
    voice: str | None = None
    ollama_model: str | None = None
    llm_provider: str | None = None
    groq_api_key: str | None = None
    groq_model: str | None = None
    stt_provider: str | None = None
    vad_rms_threshold: int | None = None
    silence_ms: int | None = None
    ivr_press_1_mode: bool | None = None
    interested_ack: str | None = None
    no_response_timeout_sec: int | None = None
    no_response_bye: str | None = None


class ChatTestRequest(BaseModel):
    text: str
    history: list[dict[str, str]] = []
    system_prompt: str | None = None
    voice: str | None = None
    include_audio_base64: bool = False


class TtsRequest(BaseModel):
    text: str
    voice: str | None = None


@app.post("/tts")
async def tts_wav(payload: TtsRequest) -> Any:
    from fastapi.responses import Response

    pcm = await synthesize_hindi_pcm16(payload.text, payload.voice)
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm)
    return Response(content=buf.getvalue(), media_type="audio/wav")


@app.get("/health")
async def health() -> JSONResponse:
    ollama_ok = False
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{OLLAMA_URL}/api/tags")
            ollama_ok = r.status_code == 200
    except Exception:
        ollama_ok = False
    voices = EDGE_VOICES + sorted(p.name for p in PIPER_MODELS_DIR.glob("*.onnx"))
    return JSONResponse(
        {
            "status": "ok",
            "ollama": ollama_ok,
            "ollama_model": _agent_config["ollama_model"],
            "whisper_model": WHISPER_MODEL_NAME,
            "voices": voices,
            "active_voice": _agent_config["voice"],
        }
    )


@app.get("/config")
async def get_config() -> JSONResponse:
    safe_cfg = {k: v for k, v in _agent_config.items() if k != "groq_api_key"}
    safe_cfg["groq_api_key_set"] = bool((_agent_config.get("groq_api_key") or "").strip())
    return JSONResponse(safe_cfg)


@app.post("/config")
async def update_config(payload: ConfigUpdate) -> JSONResponse:
    for field, val in payload.model_dump(exclude_none=True).items():
        if field == "groq_api_key" and not str(val).strip():
            continue
        _agent_config[field] = val
    save_persisted_config()
    safe_cfg = {k: v for k, v in _agent_config.items() if k != "groq_api_key"}
    safe_cfg["groq_api_key_set"] = bool((_agent_config.get("groq_api_key") or "").strip())
    return JSONResponse({"ok": True, "config": safe_cfg})


@app.post("/test-chat")
async def test_chat(payload: ChatTestRequest) -> JSONResponse:
    """Local simulation endpoint for testing Hindi/Hinglish LLM + Piper TTS."""
    history = [*payload.history, {"role": "user", "content": payload.text}]
    opt_out = detect_opt_out(payload.text)
    if opt_out:
        reply = "ठीक है, हम आपका नंबर अपनी कॉलिंग सूची से हटा रहे हैं। असुविधा के लिए क्षमा करें। नमस्ते।"
    else:
        reply = await generate_reply(
            history,
            payload.system_prompt or _agent_config["system_prompt"],
            _agent_config["ollama_model"],
        )
    result: dict[str, Any] = {
        "reply": reply,
        "opt_out_detected": opt_out,
        "model": _agent_config["ollama_model"],
    }
    if payload.include_audio_base64:
        import base64

        pcm = await synthesize_hindi_pcm16(reply, payload.voice)
        result["audio_pcm16_16k_base64"] = base64.b64encode(pcm).decode("ascii")
        result["audio_bytes"] = len(pcm)
    return JSONResponse(result)


@app.websocket("/ws")
async def openline_ws(ws: WebSocket) -> None:
    """OpenLine raw 16 kHz s16le WebSocket stream with barge-in support."""
    await ws.accept()
    call_id = ws.query_params.get("callId", "unknown")
    customer_phone = ws.query_params.get("phone", "")
    system_prompt = _agent_config["system_prompt"]
    greeting = _agent_config["greeting"]
    voice_name = _agent_config["voice"]

    history: list[dict[str, str]] = []
    barge_in = asyncio.Event()
    speaking_task: asyncio.Task[None] | None = None
    audio_buffer = bytearray()
    caller_rec_buf = bytearray()
    agent_rec_buf = bytearray()
    speech_active = False
    last_voice_ts = 0.0
    closed = False
    session_stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    safe_phone = re.sub(r"[^\d+]", "", customer_phone) or "unknown"

    def save_wav(buf: bytearray, suffix: str) -> None:
        if len(buf) < 6400:  # < 0.2s
            return
        try:
            RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
            out_path = RECORDINGS_DIR / f"call_{safe_phone}_{session_stamp}_{suffix}.wav"
            with wave.open(str(out_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(bytes(buf))
            logger.info("[%s] Saved %s recording: %s (%d bytes)", call_id, suffix, out_path.name, len(buf))
        except Exception as exc:
            logger.warning("[%s] Failed to save %s recording: %s", call_id, suffix, exc)

    async def stream_tts(text: str, allow_barge_in: bool = True) -> None:
        barge_in.clear()
        logger.info("[%s] Streaming TTS (%d chars): %s", call_id, len(text), text[:50])
        pcm = await synthesize_hindi_pcm16(text, voice_name)
        frame_bytes = 640  # 20 ms at 16 kHz s16le mono
        start_ts = time.monotonic()
        sent_frames = 0
        for offset in range(0, len(pcm), frame_bytes):
            if allow_barge_in and barge_in.is_set():
                logger.info("[%s] Barge-in interrupted TTS playback", call_id)
                break
            if closed:
                break
            chunk = pcm[offset : offset + frame_bytes]
            if len(chunk) < frame_bytes:
                chunk = chunk + b"\x00" * (frame_bytes - len(chunk))
            await ws.send_bytes(chunk)
            if len(agent_rec_buf) < 16000 * 2 * 300:  # max 5 min
                agent_rec_buf.extend(chunk)
            sent_frames += 1
            # Pre-buffer first 4 frames (80 ms) to prevent phone AudioTrack underrun
            if sent_frames > 4:
                target_ts = start_ts + (sent_frames - 4) * 0.02
                delay = target_ts - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)

    async def report_event(event_type: str, text: str) -> None:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                await client.post(
                    f"{DASHBOARD_INTERNAL_URL}/api/internal/agent-event",
                    json={"call_id": call_id, "phone": customer_phone, "event": event_type, "text": text},
                )
        except Exception:
            pass

    async def handle_utterance(pcm_bytes: bytes) -> None:
        nonlocal speaking_task, last_response_ts
        if _agent_config.get("stt_provider") == "groq" and (_agent_config.get("groq_api_key") or "").strip():
            transcript = await transcribe_groq_pcm16(pcm_bytes)
        else:
            transcript = await asyncio.to_thread(transcribe_pcm16, pcm_bytes)
        if not transcript or len(re.sub(r"[\W_]+", "", transcript)) < 2:
            return
        last_response_ts = time.monotonic()
        logger.info("[%s] Caller: %s", call_id, transcript)
        await report_event("caller_transcript", transcript)
        history.append({"role": "user", "content": transcript})

        if detect_opt_out(transcript):
            await report_event("opt_out", transcript)
            reply = "ठीक है, हम आपका नंबर अपनी कॉलिंग सूची से हटा रहे हैं। असुविधा के लिए क्षमा करें। नमस्ते।"
            history.append({"role": "assistant", "content": reply})
            speaking_task = asyncio.create_task(stream_tts(reply))
            await speaking_task
            await ws.close()
            return

        if _agent_config.get("ivr_press_1_mode") and detect_interested_speech(transcript):
            await report_event("interested", f"Voice response: {transcript}")
            ack = str(_agent_config.get("interested_ack") or "धन्यवाद! आपका नंबर सेव कर लिया गया है। नमस्ते।")
            history.append({"role": "assistant", "content": ack})
            await report_event("agent_reply", ack)
            speaking_task = asyncio.create_task(stream_tts(ack, allow_barge_in=False))
            await speaking_task
            await ws.close()
            return

        reply = await generate_reply(history, system_prompt, _agent_config["ollama_model"])
        logger.info("[%s] Agent: %s", call_id, reply)
        await report_event("agent_reply", reply)
        history.append({"role": "assistant", "content": reply})
        speaking_task = asyncio.create_task(stream_tts(reply))

    voiced_frames = 0
    greeting_sent = False
    dtmf_buf = bytearray()
    dtmf_hits = 0
    interested_saved = False
    diag_max_rms = 0.0
    diag_frames = 0
    diag_last_ts = time.monotonic()
    last_response_ts = time.monotonic()
    idle_task: asyncio.Task[None] | None = None

    async def idle_timeout_watcher() -> None:
        nonlocal speaking_task, closed
        timeout_sec = max(10, int(_agent_config.get("no_response_timeout_sec") or 30))
        while not closed and not interested_saved:
            await asyncio.sleep(1.0)
            if closed or interested_saved:
                break
            if speaking_task and not speaking_task.done():
                continue
            if time.monotonic() - last_response_ts >= timeout_sec:
                bye = str(_agent_config.get("no_response_bye") or "कोई जवाब नहीं मिला। आपका समय देने के लिए धन्यवाद! नमस्ते।")
                logger.info("[%s] No response for %ds — saying thank you & hanging up", call_id, timeout_sec)
                await report_event("agent_reply", bye)
                speaking_task = asyncio.create_task(stream_tts(bye, allow_barge_in=False))
                await speaking_task
                closed = True
                await ws.close()
                break

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            if msg.get("text") is not None:
                data = json.loads(msg["text"])
                if data.get("type") == "stop" or data.get("event") == "stop":
                    break
                continue
            raw_bytes = msg.get("bytes")
            if not raw_bytes:
                continue
            if len(caller_rec_buf) < 16000 * 2 * 300:  # max 5 min
                caller_rec_buf.extend(raw_bytes)
            if not interested_saved:
                dtmf_buf.extend(raw_bytes)
                if len(dtmf_buf) >= 1280:  # 40 ms window
                    window = bytes(dtmf_buf[:1280])
                    del dtmf_buf[:640]
                    if is_dtmf_digit_1(window):
                        dtmf_hits += 1
                        if dtmf_hits >= 2:
                            interested_saved = True
                            logger.info("[%s] DTMF '1' detected from %s!", call_id, customer_phone)
                            await report_event("interested", "Customer pressed 1 (DTMF)")
                            ack = str(_agent_config.get("interested_ack") or "धन्यवाद! आपका नंबर सेव कर लिया गया है। नमस्ते।")
                            asyncio.create_task(report_event("agent_reply", ack))
                            speaking_task = asyncio.create_task(stream_tts(ack, allow_barge_in=False))
                            await speaking_task
                            await ws.close()
                            break
                    else:
                        dtmf_hits = 0
            if not greeting_sent:
                greeting_sent = True
                last_response_ts = time.monotonic()
                history.append({"role": "assistant", "content": greeting})
                asyncio.create_task(report_event("agent_reply", greeting))
                speaking_task = asyncio.create_task(stream_tts(greeting, allow_barge_in=False))
                idle_task = asyncio.create_task(idle_timeout_watcher())
            samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
            now = time.monotonic()
            diag_frames += 1
            if rms > diag_max_rms:
                diag_max_rms = rms
            if now - diag_last_ts >= 2.0:
                logger.info("[%s] Audio stats: frames=%d max_rms=%.0f threshold=%d", call_id, diag_frames, diag_max_rms, _agent_config["vad_rms_threshold"])
                diag_max_rms = 0.0
                diag_frames = 0
                diag_last_ts = now

            if rms >= _agent_config["vad_rms_threshold"]:
                voiced_frames += 1
                if voiced_frames >= 8 and speaking_task and not speaking_task.done():
                    barge_in.set()
                speech_active = True
                last_voice_ts = now
                audio_buffer.extend(raw_bytes)
            elif speech_active:
                voiced_frames = 0
                audio_buffer.extend(raw_bytes)
                if (now - last_voice_ts) * 1000 >= _agent_config["silence_ms"]:
                    utterance = bytes(audio_buffer)
                    audio_buffer.clear()
                    speech_active = False
                    if len(utterance) >= 8000:
                        asyncio.create_task(handle_utterance(utterance))
            else:
                voiced_frames = 0
    except WebSocketDisconnect:
        pass
    finally:
        closed = True
        barge_in.set()
        if idle_task and not idle_task.done():
            idle_task.cancel()
        save_wav(caller_rec_buf, "caller")
        save_wav(agent_rec_buf, "ai")
        logger.info("[%s] Voice session closed", call_id)

