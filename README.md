# AirSupport — AI Outbound Calling System

Self-hosted SIM-based AI outbound calling platform built on OpenLine, featuring:

- **`android/`** — Custom **AirSupport** Kotlin Android app (Emerald Dark UI, Auto SIM 1 selection, Host-phone mic auto-mute, Permanent `ShellServer`, 1-tap Step 3 auto-retry, Startup all-permissions, diagnostic logs).
- **`server/`** — OpenLine Node.js (`>=22.13`) + SQLite voice gateway (REST API, WebSocket media relay, QR pairing console, HMAC webhooks).
- **`ai-agent/`** — FastAPI Hindi/Hinglish Voice Agent (`Groq` `qwen/qwen3.8-27b` LLM + `whisper-large-v3` STT + `edge-tts` neural Hindi voices / `piper-tts` fallback, DTMF Press-1 Goertzel detector, 30s auto thank-you & hangup, drift-free 20 ms pacer, call WAV recording, persistent config).
- **`dashboard/`** — FastAPI + SQLite **AirSupport** Admin Dashboard (Modern Emerald Dark sidebar UI, JWT auth, customers & CSV import/export, consent & DNC enforcement, `Interested Leads` Press-1 table + CSV export, live call transcript + `▶ Play` TTS, call recordings player, live OpenLine status sync & Hangup).
- **`.github/workflows/build-apk.yml`** — GitHub Actions workflow to build the Android APK automatically.

## Setup

1. Copy each `.env.example` to `.env` and fill in your own secrets (`HTTP_GATEWAY_API_KEY`, `WEBHOOK_SECRET`, `DASHBOARD_JWT_SECRET`, `DASHBOARD_FERNET_KEY`, `DASHBOARD_ADMIN_PASSWORD`, `GROQ_API_KEY`).
2. **Server:** `cd server && npm install && npm run build && npm start`
3. **Voice Agent:** `cd ai-agent && pip install fastapi uvicorn websockets httpx numpy faster-whisper piper-tts edge-tts && uvicorn voice_agent:app --host 127.0.0.1 --port 8789`
4. **Dashboard:** `cd dashboard && uvicorn app:app --host 127.0.0.1 --port 8788`
5. **Android APK:** Download from [Releases](https://github.com/singhtttt5/calling/releases) or build with GitHub Actions.

## Compliance

Only place outbound calls to customers with explicit consent. Honor DNC/opt-out requests and applicable telecom/TRAI/DLT regulations. Clearly disclose automated/AI assistance.
