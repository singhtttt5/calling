# OpenLine & AI Outbound Calling System — Installation Log

- **Date:** 2026-12-20
- **Host:** `instance-20261018-2031` (Ubuntu 24.04.5 LTS, `aarch64`)
- **Workspace:** `/home/user/Downloads/calling`

## Steps

1. Cloned `https://github.com/Manohar-k-Reddy/openline.git` (`v0.1.0`).
2. Downloaded `OpenLine-0.1.0.apk` to `/home/user/Downloads/calling/downloads/OpenLine-0.1.0.apk`.
3. Configured `openline/server/.env` and started `openline-server.service` on `127.0.0.1:8787`.
4. Backed up `/home/user/.local/nginx/nginx.conf` to `/home/user/.local/nginx/nginx.conf.bak.20261220` and added:
   - `https://airtelsupport.duckdns.org/calling/` -> `127.0.0.1:8788` (Admin Dashboard)
   - `https://airtelsupport.duckdns.org/calling/downloads/OpenLine-0.1.0.apk` -> `/home/user/Downloads/calling/downloads/OpenLine-0.1.0.apk`
   - `https://airtelsupport.duckdns.org:8443/` -> `127.0.0.1:8787` (OpenLine Server + WebSocket)
5. Installed Ollama `0.40.25` (`ollama.service`), pulled `qwen2.5:3b`, installed `faster-whisper` + `piper-tts`, and downloaded Hindi voices (`hi_IN-rohan-medium.onnx`, `hi_IN-priyamvada-medium.onnx`).
6. Started `openline-voice-agent.service` (`127.0.0.1:8789`) and `openline-dashboard.service` (`127.0.0.1:8788`).
7. Verified all Phase 7 simulation tests, compliance blocks, Hindi AI TTS/LLM, OpenLine `e2e-client.mjs`, and `systemd --user` restart recovery.
