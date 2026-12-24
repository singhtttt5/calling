"""FastAPI backend for the OpenLine AI Outbound Calling Admin Dashboard."""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import json
import logging
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import jwt
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from db import (
    decrypt_secret,
    encrypt_secret,
    get_db,
    init_db,
    log_audit,
    pwd_context,
    rows_to_dicts,
    utcnow,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("calling-dashboard")

JWT_SECRET = os.getenv("DASHBOARD_JWT_SECRET", "")
if not JWT_SECRET:
    raise RuntimeError("DASHBOARD_JWT_SECRET is required")

ADMIN_EMAIL = os.getenv("DASHBOARD_ADMIN_EMAIL", "admin@openline.local")
ADMIN_PASSWORD = os.getenv("DASHBOARD_ADMIN_PASSWORD", "")
OPENLINE_URL = os.getenv("OPENLINE_URL", "http://127.0.0.1:8787").rstrip("/")
OPENLINE_API_KEY = os.getenv("OPENLINE_API_KEY", "")
OPENLINE_WEBHOOK_SECRET = os.getenv("OPENLINE_WEBHOOK_SECRET", "")
VOICE_AGENT_URL = os.getenv("VOICE_AGENT_URL", "http://127.0.0.1:8789").rstrip("/")
VOICE_AGENT_PUBLIC_WS = os.getenv("VOICE_AGENT_PUBLIC_WS", "ws://127.0.0.1:8789/ws")
APK_DOWNLOAD_URL = os.getenv(
    "APK_DOWNLOAD_URL",
    "https://airtelsupport.duckdns.org/calling/downloads/OpenLine-0.1.0.apk",
)
OPENLINE_CONSOLE_URL = os.getenv("OPENLINE_CONSOLE_URL", "https://airtelsupport.duckdns.org:8443")

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="OpenLine AI Outbound Calling Dashboard")
security = HTTPBearer(auto_error=False)

# Sliding-window in-memory rate limiter: key -> list[timestamps]
_rate_buckets: dict[str, list[float]] = defaultdict(list)
_live_transcripts: list[dict[str, str]] = []


def check_rate_limit(bucket_key: str, max_requests: int, window_sec: int) -> None:
    now = time.monotonic()
    entries = [t for t in _rate_buckets[bucket_key] if now - t < window_sec]
    if len(entries) >= max_requests:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please retry later.")
    entries.append(now)
    _rate_buckets[bucket_key] = entries


def normalize_phone(raw: str) -> str:
    cleaned = re.sub(r"[^\d+]", "", raw.strip())
    if not cleaned.startswith("+") and len(cleaned) == 10:
        cleaned = "+91" + cleaned
    return cleaned


def create_jwt(email: str, role: str) -> str:
    payload = {
        "sub": email,
        "role": role,
        "exp": datetime.now(timezone.utc) + timedelta(hours=12),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(security),
) -> dict[str, str]:
    if not credentials:
        raise HTTPException(status_code=401, detail="Authentication required")
    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET, algorithms=["HS256"])
        return {"email": str(payload["sub"]), "role": str(payload.get("role", "admin"))}
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired token") from exc


@app.on_event("startup")
def on_startup() -> None:
    if not ADMIN_PASSWORD:
        raise RuntimeError("DASHBOARD_ADMIN_PASSWORD is required")
    init_db(ADMIN_EMAIL, ADMIN_PASSWORD)
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS live_transcripts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                time TEXT NOT NULL,
                phone TEXT DEFAULT '',
                event TEXT NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS interested_leads (
                phone TEXT PRIMARY KEY,
                source TEXT DEFAULT 'press_1',
                note TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        if OPENLINE_API_KEY:
            conn.execute(
                """
                INSERT INTO settings (key, value, encrypted, updated_at)
                VALUES ('openline_api_key', ?, 1, ?)
                ON CONFLICT(key) DO UPDATE SET value=excluded.value, encrypted=1, updated_at=excluded.updated_at
                """,
                (encrypt_secret(OPENLINE_API_KEY), utcnow()),
            )
    logger.info("Dashboard initialized successfully")


def get_openline_key() -> str:
    with get_db() as conn:
        row = conn.execute("SELECT value, encrypted FROM settings WHERE key = 'openline_api_key'").fetchone()
        if row:
            return decrypt_secret(row["value"]) if row["encrypted"] else row["value"]
    return OPENLINE_API_KEY


# --- Models ---


class LoginRequest(BaseModel):
    email: str
    password: str


class PasswordChangeRequest(BaseModel):
    current_password: str
    new_password: str


class CustomerCreate(BaseModel):
    name: str
    phone: str
    language: str = "hi"
    consent_status: str = "pending"
    consent_source: str = ""
    tags: str = ""


class ConsentUpdate(BaseModel):
    consent_status: str
    consent_source: str = "admin_verified"


class DncCreate(BaseModel):
    phone: str
    reason: str = "Customer requested opt-out"
    source: str = "admin"


class CampaignCreate(BaseModel):
    name: str
    device_id: str = ""
    system_prompt: str
    greeting: str
    voice: str = "hi_IN-rohan-medium.onnx"
    dlt_template_id: str = ""
    dlt_verified: bool = False
    simulation_mode: bool = True


class OutboundCallRequest(BaseModel):
    customer_id: int | None = None
    phone: str | None = None
    device_id: str = ""
    campaign_id: int | None = None
    simulation: bool = True


class AgentSettingsUpdate(BaseModel):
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


class TestChatPayload(BaseModel):
    text: str
    history: list[dict[str, str]] = []
    include_audio_base64: bool = False


# --- Routes ---


@app.get("/", response_class=HTMLResponse)
def serve_dashboard() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health() -> JSONResponse:
    openline_ok = False
    agent_ok = False
    async with httpx.AsyncClient(timeout=3.0) as client:
        try:
            r = await client.get(f"{OPENLINE_URL}/v1/auth/status")
            openline_ok = r.status_code == 200
        except Exception:
            pass
        try:
            r = await client.get(f"{VOICE_AGENT_URL}/health")
            agent_ok = r.status_code == 200
        except Exception:
            pass
    return JSONResponse(
        {
            "status": "ok",
            "openline_backend": openline_ok,
            "voice_agent": agent_ok,
            "apk_download_url": APK_DOWNLOAD_URL,
            "openline_console_url": OPENLINE_CONSOLE_URL,
        }
    )


@app.post("/api/auth/login")
def login(payload: LoginRequest, request: Request) -> JSONResponse:
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(f"login:{client_ip}", max_requests=10, window_sec=60)
    with get_db() as conn:
        user = conn.execute("SELECT * FROM users WHERE email = ?", (payload.email.strip(),)).fetchone()
        if not user or not pwd_context.verify(payload.password, user["password_hash"]):
            log_audit(conn, payload.email, "login_failed", ip_address=client_ip)
            raise HTTPException(status_code=401, detail="Invalid email or password")
        token = create_jwt(user["email"], user["role"])
        log_audit(conn, user["email"], "login_success", ip_address=client_ip)
        return JSONResponse({"token": token, "email": user["email"], "role": user["role"]})


@app.get("/api/auth/me")
def me(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    return JSONResponse(user)


@app.post("/api/auth/change-password")
def change_password(
    payload: PasswordChangeRequest,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    if len(payload.new_password) < 10:
        raise HTTPException(status_code=400, detail="New password must be at least 10 characters")
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE email = ?", (user["email"],)).fetchone()
        if not row or not pwd_context.verify(payload.current_password, row["password_hash"]):
            raise HTTPException(status_code=400, detail="Current password incorrect")
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE email = ?",
            (pwd_context.hash(payload.new_password), user["email"]),
        )
        log_audit(conn, user["email"], "password_changed", ip_address=request.client.host if request.client else "")
    return JSONResponse({"ok": True})


# --- Customers & CSV ---


@app.get("/api/customers")
def list_customers(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM customers ORDER BY id DESC").fetchall()
        return JSONResponse({"customers": rows_to_dicts(rows)})


@app.post("/api/customers")
def create_customer(
    payload: CustomerCreate,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    phone = normalize_phone(payload.phone)
    if len(phone) < 8:
        raise HTTPException(status_code=400, detail="Invalid phone number")
    consent_ts = utcnow() if payload.consent_status == "granted" else ""
    with get_db() as conn:
        dnc_row = conn.execute("SELECT phone FROM dnc_list WHERE phone = ?", (phone,)).fetchone()
        try:
            cur = conn.execute(
                """
                INSERT INTO customers (name, phone, language, consent_status, consent_source, consent_timestamp, dnc, tags, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.name.strip(),
                    phone,
                    payload.language,
                    payload.consent_status,
                    payload.consent_source,
                    consent_ts,
                    1 if dnc_row else 0,
                    payload.tags,
                    utcnow(),
                ),
            )
        except Exception as exc:
            raise HTTPException(status_code=409, detail="Customer with this phone already exists") from exc
        log_audit(conn, user["email"], "customer_created", target=phone, ip_address=request.client.host if request.client else "")
        return JSONResponse({"id": cur.lastrowid, "phone": phone}, status_code=201)


@app.post("/api/customers/{customer_id}/consent")
def update_consent(
    customer_id: int,
    payload: ConsentUpdate,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    if payload.consent_status not in {"granted", "revoked", "pending"}:
        raise HTTPException(status_code=400, detail="Invalid consent_status")
    with get_db() as conn:
        row = conn.execute("SELECT * FROM customers WHERE id = ?", (customer_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Customer not found")
        conn.execute(
            "UPDATE customers SET consent_status = ?, consent_source = ?, consent_timestamp = ? WHERE id = ?",
            (payload.consent_status, payload.consent_source, utcnow(), customer_id),
        )
        if payload.consent_status == "revoked":
            conn.execute("UPDATE customers SET dnc = 1 WHERE id = ?", (customer_id,))
            conn.execute(
                "INSERT OR IGNORE INTO dnc_list (phone, reason, source, created_at) VALUES (?, 'Consent revoked', ?, ?)",
                (row["phone"], payload.consent_source, utcnow()),
            )
        log_audit(
            conn,
            user["email"],
            "consent_updated",
            target=row["phone"],
            details=f"{payload.consent_status} ({payload.consent_source})",
            ip_address=request.client.host if request.client else "",
        )
    return JSONResponse({"ok": True})


@app.delete("/api/customers/{customer_id}")
def delete_customer(
    customer_id: int,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    with get_db() as conn:
        conn.execute("DELETE FROM customers WHERE id = ?", (customer_id,))
        log_audit(conn, user["email"], "customer_deleted", target=str(customer_id), ip_address=request.client.host if request.client else "")
    return JSONResponse({"ok": True})


@app.post("/api/customers/import-csv")
async def import_csv(
    request: Request,
    file: UploadFile = File(...),
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    content = (await file.read()).decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(io.StringIO(content))
    imported = 0
    skipped = 0
    with get_db() as conn:
        for row in reader:
            name = (row.get("name") or "").strip()
            raw_phone = (row.get("phone") or "").strip()
            if not name or not raw_phone:
                skipped += 1
                continue
            phone = normalize_phone(raw_phone)
            consent_status = (row.get("consent_status") or "pending").strip().lower()
            if consent_status not in {"granted", "revoked", "pending"}:
                consent_status = "pending"
            consent_source = (row.get("consent_source") or "csv_import").strip()
            consent_ts = utcnow() if consent_status == "granted" else ""
            dnc_row = conn.execute("SELECT phone FROM dnc_list WHERE phone = ?", (phone,)).fetchone()
            try:
                conn.execute(
                    """
                    INSERT INTO customers (name, phone, language, consent_status, consent_source, consent_timestamp, dnc, tags, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        name,
                        phone,
                        (row.get("language") or "hi").strip(),
                        consent_status,
                        consent_source,
                        consent_ts,
                        1 if dnc_row or consent_status == "revoked" else 0,
                        (row.get("tags") or "").strip(),
                        utcnow(),
                    ),
                )
                imported += 1
            except Exception:
                skipped += 1
        log_audit(conn, user["email"], "csv_imported", details=f"imported={imported}, skipped={skipped}", ip_address=request.client.host if request.client else "")
    return JSONResponse({"imported": imported, "skipped": skipped})


@app.get("/api/customers/export-csv")
def export_csv(user: dict[str, str] = Depends(get_current_user)) -> StreamingResponse:
    with get_db() as conn:
        rows = conn.execute("SELECT name, phone, language, consent_status, consent_source, consent_timestamp, dnc, tags FROM customers ORDER BY id DESC").fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["name", "phone", "language", "consent_status", "consent_source", "consent_timestamp", "dnc", "tags"])
    for r in rows:
        writer.writerow([r["name"], r["phone"], r["language"], r["consent_status"], r["consent_source"], r["consent_timestamp"], r["dnc"], r["tags"]])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=customers.csv"},
    )


# --- Do Not Call (DNC) ---


@app.get("/api/dnc")
def list_dnc(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM dnc_list ORDER BY created_at DESC").fetchall()
        return JSONResponse({"dnc": rows_to_dicts(rows)})


@app.post("/api/dnc")
def add_dnc(
    payload: DncCreate,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    phone = normalize_phone(payload.phone)
    with get_db() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO dnc_list (phone, reason, source, created_at) VALUES (?, ?, ?, ?)",
            (phone, payload.reason, payload.source, utcnow()),
        )
        conn.execute("UPDATE customers SET dnc = 1, consent_status = 'revoked' WHERE phone = ?", (phone,))
        log_audit(conn, user["email"], "dnc_added", target=phone, details=payload.reason, ip_address=request.client.host if request.client else "")
    return JSONResponse({"ok": True, "phone": phone})


@app.delete("/api/dnc/{phone}")
def remove_dnc(
    phone: str,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    norm = normalize_phone(phone)
    with get_db() as conn:
        conn.execute("DELETE FROM dnc_list WHERE phone = ?", (norm,))
        conn.execute("UPDATE customers SET dnc = 0 WHERE phone = ?", (norm,))
        log_audit(conn, user["email"], "dnc_removed", target=norm, ip_address=request.client.host if request.client else "")
    return JSONResponse({"ok": True})


# --- AI Voice Agent Settings & Local Simulation ---


@app.get("/api/agent/settings")
async def get_agent_settings(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            r = await client.get(f"{VOICE_AGENT_URL}/config")
            cfg = r.json()
            h = await client.get(f"{VOICE_AGENT_URL}/health")
            health_data = h.json()
            return JSONResponse({"config": cfg, "health": health_data})
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Voice agent unreachable: {exc}") from exc


@app.post("/api/agent/settings")
async def update_agent_settings(
    payload: AgentSettingsUpdate,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    async with httpx.AsyncClient(timeout=5.0) as client:
        r = await client.post(f"{VOICE_AGENT_URL}/config", json=payload.model_dump(exclude_none=True))
        r.raise_for_status()
    with get_db() as conn:
        log_audit(conn, user["email"], "agent_settings_updated", details=json.dumps(payload.model_dump(exclude_none=True)), ip_address=request.client.host if request.client else "")
    return JSONResponse(r.json())


@app.post("/api/agent/test-chat")
async def test_agent_chat(
    payload: TestChatPayload,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    async with httpx.AsyncClient(timeout=45.0) as client:
        r = await client.post(f"{VOICE_AGENT_URL}/test-chat", json=payload.model_dump())
        r.raise_for_status()
        return JSONResponse(r.json())


@app.post("/api/agent/tts")
async def agent_tts(
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> StreamingResponse:
    body = await request.json()
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.post(f"{VOICE_AGENT_URL}/tts", json=body)
        r.raise_for_status()
        return StreamingResponse(iter([r.content]), media_type="audio/wav")


# --- OpenLine Devices ---


@app.get("/api/devices")
async def list_devices(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    api_key = get_openline_key()
    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            r = await client.get(
                f"{OPENLINE_URL}/v1/devices",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if r.status_code != 200:
                return JSONResponse({"devices": [], "error": r.text})
            return JSONResponse(r.json())
        except Exception as exc:
            return JSONResponse({"devices": [], "error": str(exc)})


# --- Campaigns & Compliance-Gated Outbound Calling ---


def verify_call_compliance(conn: Any, phone: str) -> tuple[bool, str, int | None]:
    dnc = conn.execute("SELECT phone FROM dnc_list WHERE phone = ?", (phone,)).fetchone()
    if dnc:
        return False, "Blocked: phone is on Do Not Call (DNC) list", None
    customer = conn.execute("SELECT * FROM customers WHERE phone = ?", (phone,)).fetchone()
    if not customer:
        return False, "Blocked: customer record with explicit consent not found", None
    if customer["dnc"]:
        return False, "Blocked: customer marked DNC", customer["id"]
    if customer["consent_status"] != "granted":
        return False, f"Blocked: customer consent_status is '{customer['consent_status']}' (must be 'granted')", customer["id"]
    return True, "ok", customer["id"]


async def dispatch_call(
    conn: Any,
    phone: str,
    device_id: str,
    campaign_id: int | None,
    customer_id: int | None,
    simulation: bool,
) -> dict[str, Any]:
    now = utcnow()
    if simulation:
        cur = conn.execute(
            """
            INSERT INTO calls (openline_call_id, campaign_id, customer_id, phone, device_id, status, simulation, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 'simulated_completed', 1, ?, ?)
            """,
            (f"sim-{int(time.time()*1000)}", campaign_id, customer_id, phone, device_id or "sim-device", now, now),
        )
        return {"id": cur.lastrowid, "status": "simulated_completed", "simulation": True}

    if not device_id or device_id == "auto":
        api_key = get_openline_key()
        async with httpx.AsyncClient(timeout=5.0) as client:
            dr = await client.get(f"{OPENLINE_URL}/v1/devices", headers={"Authorization": f"Bearer {api_key}"})
            devs = dr.json().get("devices", []) if dr.status_code == 200 else []
            online = [d for d in devs if d.get("connected")]
            if not online:
                raise HTTPException(status_code=400, detail="No OpenLine Android device is currently online")
            device_id = online[-1]["id"]

    api_key = get_openline_key()
    ws_url = f"{VOICE_AGENT_PUBLIC_WS}?phone={phone}"
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(
            f"{OPENLINE_URL}/v1/calls",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "deviceId": device_id,
                "to": phone,
                "stream": {"url": ws_url, "format": "raw"},
            },
        )
        if resp.status_code >= 400:
            cur = conn.execute(
                """
                INSERT INTO calls (openline_call_id, campaign_id, customer_id, phone, device_id, status, simulation, error_message, created_at, updated_at)
                VALUES ('', ?, ?, ?, ?, 'failed', 0, ?, ?, ?)
                """,
                (campaign_id, customer_id, phone, device_id, resp.text, now, now),
            )
            return {"id": cur.lastrowid, "status": "failed", "error": resp.text}
        data = resp.json()
        ol_id = data.get("call", {}).get("id") or data.get("id") or ""
        cur = conn.execute(
            """
            INSERT INTO calls (openline_call_id, campaign_id, customer_id, phone, device_id, status, simulation, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 'dialing', 0, ?, ?)
            """,
            (ol_id, campaign_id, customer_id, phone, device_id, now, now),
        )
        return {"id": cur.lastrowid, "openline_call_id": ol_id, "status": "dialing", "simulation": False}


@app.get("/api/campaigns")
def list_campaigns(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM campaigns ORDER BY id DESC").fetchall()
        return JSONResponse({"campaigns": rows_to_dicts(rows)})


@app.post("/api/campaigns")
def create_campaign(
    payload: CampaignCreate,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    with get_db() as conn:
        cur = conn.execute(
            """
            INSERT INTO campaigns (name, device_id, system_prompt, greeting, voice, status, dlt_template_id, dlt_verified, simulation_mode, created_at)
            VALUES (?, ?, ?, ?, ?, 'ready', ?, ?, ?, ?)
            """,
            (
                payload.name,
                payload.device_id,
                payload.system_prompt,
                payload.greeting,
                payload.voice,
                payload.dlt_template_id,
                1 if payload.dlt_verified else 0,
                1 if payload.simulation_mode else 0,
                utcnow(),
            ),
        )
        log_audit(conn, user["email"], "campaign_created", target=payload.name, ip_address=request.client.host if request.client else "")
        return JSONResponse({"id": cur.lastrowid}, status_code=201)


@app.post("/api/campaigns/{campaign_id}/run")
async def run_campaign(
    campaign_id: int,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    check_rate_limit(f"campaign:{user['email']}", max_requests=5, window_sec=60)
    with get_db() as conn:
        camp = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
        if not camp:
            raise HTTPException(status_code=404, detail="Campaign not found")
        if not camp["simulation_mode"] and not camp["dlt_verified"]:
            raise HTTPException(
                status_code=403,
                detail="Bulk live calling blocked: TRAI/DLT verification and telecom permissions must be verified first.",
            )
        customers = conn.execute("SELECT * FROM customers").fetchall()
        results = {"queued_or_simulated": 0, "suppressed": 0}
        for cust in customers:
            allowed, _, cust_id = verify_call_compliance(conn, cust["phone"])
            if not allowed:
                results["suppressed"] += 1
                continue
            await dispatch_call(
                conn,
                cust["phone"],
                camp["device_id"],
                campaign_id,
                cust_id,
                bool(camp["simulation_mode"]),
            )
            results["queued_or_simulated"] += 1
        conn.execute("UPDATE campaigns SET status = 'completed' WHERE id = ?", (campaign_id,))
        log_audit(
            conn,
            user["email"],
            "campaign_executed",
            target=str(campaign_id),
            details=json.dumps(results),
            ip_address=request.client.host if request.client else "",
        )
        return JSONResponse(results)


@app.post("/api/calls/outbound")
async def place_outbound_call(
    payload: OutboundCallRequest,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    check_rate_limit(f"call:{user['email']}", max_requests=15, window_sec=60)
    with get_db() as conn:
        phone = payload.phone
        if payload.customer_id and not phone:
            c = conn.execute("SELECT phone FROM customers WHERE id = ?", (payload.customer_id,)).fetchone()
            if not c:
                raise HTTPException(status_code=404, detail="Customer not found")
            phone = c["phone"]
        if not phone:
            raise HTTPException(status_code=400, detail="phone or customer_id is required")
        phone = normalize_phone(phone)

        allowed, reason, cust_id = verify_call_compliance(conn, phone)
        if not allowed:
            log_audit(conn, user["email"], "call_blocked_compliance", target=phone, details=reason, ip_address=request.client.host if request.client else "")
            raise HTTPException(status_code=403, detail=reason)

        res = await dispatch_call(conn, phone, payload.device_id, payload.campaign_id, cust_id, payload.simulation)
        log_audit(conn, user["email"], "call_dispatched", target=phone, details=json.dumps(res), ip_address=request.client.host if request.client else "")
        return JSONResponse(res)


@app.get("/api/calls")
async def list_calls(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    api_key = get_openline_key()
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(
                f"{OPENLINE_URL}/v1/calls?limit=50",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            if r.status_code == 200:
                ol_calls = {c["id"]: c.get("state", "") for c in r.json().get("calls", []) if c.get("id")}
                if ol_calls:
                    with get_db() as conn:
                        rows = conn.execute(
                            "SELECT id, openline_call_id, status FROM calls WHERE openline_call_id != '' ORDER BY id DESC LIMIT 50"
                        ).fetchall()
                        for row in rows:
                            new_state = ol_calls.get(row["openline_call_id"])
                            if new_state and new_state != row["status"]:
                                conn.execute(
                                    "UPDATE calls SET status = ?, updated_at = ? WHERE id = ?",
                                    (new_state, utcnow(), row["id"]),
                                )
    except Exception:
        pass
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM calls ORDER BY id DESC LIMIT 200").fetchall()
        return JSONResponse({"calls": rows_to_dicts(rows)})


@app.post("/api/calls/{call_id}/hangup")
async def hangup_call(
    call_id: int,
    request: Request,
    user: dict[str, str] = Depends(get_current_user),
) -> JSONResponse:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM calls WHERE id = ?", (call_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Call not found")
        ol_id = row["openline_call_id"]
    if ol_id:
        api_key = get_openline_key()
        async with httpx.AsyncClient(timeout=5.0) as client:
            await client.post(
                f"{OPENLINE_URL}/v1/calls/{ol_id}/hangup",
                headers={"Authorization": f"Bearer {api_key}"},
            )
    with get_db() as conn:
        conn.execute("UPDATE calls SET status = 'ended', updated_at = ? WHERE id = ?", (utcnow(), call_id))
        log_audit(conn, user["email"], "call_hangup", target=str(call_id), ip_address=request.client.host if request.client else "")
    return JSONResponse({"ok": True})


@app.get("/api/calls/live-transcripts")
def get_live_transcripts(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT time, phone, event, text FROM live_transcripts ORDER BY id DESC LIMIT 50"
        ).fetchall()
    return JSONResponse({"events": list(reversed(rows_to_dicts(rows)))})


RECORDINGS_DIR = Path(os.getenv("RECORDINGS_DIR", "/home/user/Downloads/calling/dashboard/data/recordings"))


@app.get("/api/recordings")
def list_recordings(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    import struct
    import wave

    if not RECORDINGS_DIR.exists():
        return JSONResponse({"recordings": []})
    items: list[dict[str, Any]] = []
    for p in sorted(RECORDINGS_DIR.glob("*.wav"), key=lambda x: x.stat().st_mtime, reverse=True)[:40]:
        peak = 0
        duration = 0.0
        try:
            with wave.open(str(p), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 16000
                duration = round(frames / float(rate), 1)
                raw = wf.readframes(min(frames, rate * 30))
                if len(raw) >= 2:
                    samples = struct.unpack(f"<{len(raw)//2}h", raw)
                    peak = max(abs(s) for s in samples)
        except Exception:
            pass
        side = "caller" if "_caller.wav" in p.name else ("ai" if "_ai.wav" in p.name else "other")
        items.append(
            {
                "filename": p.name,
                "side": side,
                "size_bytes": p.stat().st_size,
                "duration_sec": duration,
                "peak_level": peak,
                "has_audio": peak > 100,
                "created_at": datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return JSONResponse({"recordings": items})


@app.get("/api/recordings/{filename}")
def get_recording_file(
    filename: str,
    user: dict[str, str] = Depends(get_current_user),
) -> StreamingResponse:
    safe_name = Path(filename).name
    if not safe_name.endswith(".wav"):
        raise HTTPException(status_code=400, detail="Invalid recording filename")
    target = (RECORDINGS_DIR / safe_name).resolve()
    if not str(target).startswith(str(RECORDINGS_DIR.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Recording not found")
    return StreamingResponse(
        iter([target.read_bytes()]),
        media_type="audio/wav",
        headers={"Content-Disposition": f'inline; filename="{safe_name}"'},
    )


@app.get("/api/reports/summary")
def reports_summary(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    with get_db() as conn:
        total_customers = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        consented_customers = conn.execute("SELECT COUNT(*) FROM customers WHERE consent_status = 'granted' AND dnc = 0").fetchone()[0]
        dnc_count = conn.execute("SELECT COUNT(*) FROM dnc_list").fetchone()[0]
        total_calls = conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0]
        status_rows = conn.execute("SELECT status, COUNT(*) as count FROM calls GROUP BY status").fetchall()
        audit_rows = conn.execute("SELECT * FROM audit_logs ORDER BY id DESC LIMIT 50").fetchall()
        return JSONResponse(
            {
                "total_customers": total_customers,
                "consented_customers": consented_customers,
                "dnc_count": dnc_count,
                "total_calls": total_calls,
                "call_status_breakdown": rows_to_dicts(status_rows),
                "audit_logs": rows_to_dicts(audit_rows),
            }
        )


# --- Webhooks & Internal Voice Agent Events ---


@app.post("/api/webhooks/openline")
async def openline_webhook(request: Request) -> JSONResponse:
    body = await request.body()
    sig = request.headers.get("x-openline-signature", "") or request.headers.get("x-signature", "")
    ts = request.headers.get("x-openline-timestamp", "")
    if OPENLINE_WEBHOOK_SECRET and sig:
        signed_payload = f"{ts}.{body.decode('utf-8')}".encode("utf-8") if ts else body
        expected = hmac.new(OPENLINE_WEBHOOK_SECRET.encode("utf-8"), signed_payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig.replace("sha256=", ""), expected):
            raise HTTPException(status_code=401, detail="Invalid webhook signature")
    payload = json.loads(body.decode("utf-8") or "{}")
    call_id = payload.get("callId") or payload.get("call", {}).get("id") or ""
    event_type = payload.get("type") or payload.get("event") or ""
    status = payload.get("status") or payload.get("call", {}).get("status") or event_type
    if call_id and status:
        with get_db() as conn:
            conn.execute(
                "UPDATE calls SET status = ?, updated_at = ? WHERE openline_call_id = ?",
                (str(status), utcnow(), str(call_id)),
            )
    return JSONResponse({"ok": True})


@app.get("/api/public/voice-greeting")
async def public_voice_greeting() -> JSONResponse:
    async with httpx.AsyncClient(timeout=5.0) as client:
        r = await client.get(f"{VOICE_AGENT_URL}/config")
        r.raise_for_status()
        cfg = r.json()
        return JSONResponse({"greeting": cfg.get("greeting", "नमस्ते! मैं एक AI असिस्टेंट बोल रहा हूँ।")})


@app.post("/api/public/voice-turn")
async def public_voice_turn(request: Request) -> JSONResponse:
    """In-app Android SpeechRecognizer -> Groq AI -> TTS endpoint."""
    client_ip = request.client.host if request.client else "unknown"
    check_rate_limit(f"voice_turn:{client_ip}", max_requests=60, window_sec=60)
    data = await request.json()
    phone = normalize_phone(str(data.get("phone", "")))
    text = str(data.get("text", "")).strip()
    history = data.get("history") if isinstance(data.get("history"), list) else []
    if not text:
        return JSONResponse({"reply": "", "opt_out": False})

    ts = utcnow()
    with get_db() as conn:
        conn.execute(
            "INSERT INTO live_transcripts (time, phone, event, text) VALUES (?, ?, 'caller_transcript', ?)",
            (ts, phone, text),
        )
    async with httpx.AsyncClient(timeout=20.0) as client:
        r = await client.post(
            f"{VOICE_AGENT_URL}/test-chat",
            json={"text": text, "history": history},
        )
        r.raise_for_status()
        res = r.json()
    reply = str(res.get("reply", "")).strip()
    opt_out = bool(res.get("opt_out_detected", False))
    ts2 = utcnow()
    with get_db() as conn:
        if reply:
            conn.execute(
                "INSERT INTO live_transcripts (time, phone, event, text) VALUES (?, ?, 'agent_reply', ?)",
                (ts2, phone, reply),
            )
        if opt_out and phone:
            conn.execute(
                "INSERT OR REPLACE INTO dnc_list (phone, reason, source, created_at) VALUES (?, 'Caller opt-out (in-app STT)', 'inapp_stt', ?)",
                (phone, ts2),
            )
            conn.execute("UPDATE customers SET dnc = 1, consent_status = 'revoked' WHERE phone = ?", (phone,))
            log_audit(conn, "inapp-stt", "auto_opt_out", target=phone, details=text)
    return JSONResponse({"reply": reply, "opt_out": opt_out})


@app.get("/api/interested")
def list_interested(user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    with get_db() as conn:
        rows = conn.execute("SELECT * FROM interested_leads ORDER BY created_at DESC").fetchall()
    return JSONResponse({"leads": rows_to_dicts(rows)})


@app.get("/api/interested/export-csv")
def export_interested_csv(user: dict[str, str] = Depends(get_current_user)) -> StreamingResponse:
    with get_db() as conn:
        rows = conn.execute("SELECT phone, source, note, created_at FROM interested_leads ORDER BY created_at DESC").fetchall()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["phone", "source", "note", "created_at"])
    for r in rows:
        writer.writerow([r["phone"], r["source"], r["note"], r["created_at"]])
    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=interested_leads.csv"},
    )


@app.delete("/api/interested/{phone}")
def delete_interested(phone: str, user: dict[str, str] = Depends(get_current_user)) -> JSONResponse:
    norm = normalize_phone(phone)
    with get_db() as conn:
        conn.execute("DELETE FROM interested_leads WHERE phone = ?", (norm,))
    return JSONResponse({"ok": True})


@app.post("/api/internal/agent-event")
async def internal_agent_event(request: Request) -> JSONResponse:
    if request.client and request.client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(status_code=403, detail="Localhost only")
    data = await request.json()
    phone = normalize_phone(data.get("phone", ""))
    event = data.get("event", "")
    text = data.get("text", "")
    ts = utcnow()
    if text:
        _live_transcripts.append({"time": ts, "phone": phone, "event": event, "text": text})
        if len(_live_transcripts) > 100:
            del _live_transcripts[:-100]
    with get_db() as conn:
        if text:
            conn.execute(
                "INSERT INTO live_transcripts (time, phone, event, text) VALUES (?, ?, ?, ?)",
                (ts, phone, event, text),
            )
        if phone and text and event in {"caller_transcript", "agent_reply", "opt_out"}:
            row = conn.execute(
                "SELECT id, transcript_json FROM calls WHERE phone = ? ORDER BY id DESC LIMIT 1",
                (phone,),
            ).fetchone()
            if row:
                try:
                    items = json.loads(row["transcript_json"] or "[]")
                except Exception:
                    items = []
                items.append({"time": ts, "event": event, "text": text})
                conn.execute(
                    "UPDATE calls SET transcript_json = ?, updated_at = ? WHERE id = ?",
                    (json.dumps(items, ensure_ascii=False), ts, row["id"]),
                )
        if event == "interested" and phone:
            conn.execute(
                "INSERT OR REPLACE INTO interested_leads (phone, source, note, created_at) VALUES (?, 'press_1', ?, ?)",
                (phone, text, ts),
            )
            log_audit(conn, "voice-agent", "interested_lead", target=phone, details=text)
        if event == "opt_out" and phone:
            conn.execute(
                "INSERT OR REPLACE INTO dnc_list (phone, reason, source, created_at) VALUES (?, 'Caller opt-out during AI call', 'ai_voice_agent', ?)",
                (phone, ts),
            )
            conn.execute("UPDATE customers SET dnc = 1, consent_status = 'revoked' WHERE phone = ?", (phone,))
            log_audit(conn, "voice-agent", "auto_opt_out", target=phone, details=text)
    return JSONResponse({"ok": True})

