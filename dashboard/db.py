"""SQLite database, schema, and encrypted secret helpers for OpenLine Admin Dashboard."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from cryptography.fernet import Fernet
from passlib.context import CryptContext

DATA_DIR = Path(os.getenv("DASHBOARD_DATA_DIR", "/home/user/Downloads/calling/dashboard/data"))
DB_PATH = DATA_DIR / "dashboard.db"
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_fernet() -> Fernet:
    key = os.getenv("DASHBOARD_FERNET_KEY", "").strip()
    if not key:
        raise RuntimeError("DASHBOARD_FERNET_KEY environment variable is required")
    return Fernet(key.encode("utf-8"))


def encrypt_secret(value: str) -> str:
    return get_fernet().encrypt(value.encode("utf-8")).decode("utf-8")


def decrypt_secret(token: str) -> str:
    return get_fernet().decrypt(token.encode("utf-8")).decode("utf-8")


@contextmanager
def get_db() -> Iterator[sqlite3.Connection]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(admin_email: str, admin_password: str) -> None:
    with get_db() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'admin',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                phone TEXT UNIQUE NOT NULL,
                language TEXT NOT NULL DEFAULT 'hi',
                consent_status TEXT NOT NULL DEFAULT 'pending',
                consent_source TEXT DEFAULT '',
                consent_timestamp TEXT DEFAULT '',
                dnc INTEGER NOT NULL DEFAULT 0,
                tags TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dnc_list (
                phone TEXT PRIMARY KEY,
                reason TEXT DEFAULT '',
                source TEXT DEFAULT 'manual',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS campaigns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                device_id TEXT DEFAULT '',
                system_prompt TEXT NOT NULL,
                greeting TEXT NOT NULL,
                voice TEXT NOT NULL DEFAULT 'hi_IN-rohan-medium.onnx',
                status TEXT NOT NULL DEFAULT 'draft',
                dlt_template_id TEXT DEFAULT '',
                dlt_verified INTEGER NOT NULL DEFAULT 0,
                simulation_mode INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                openline_call_id TEXT DEFAULT '',
                campaign_id INTEGER,
                customer_id INTEGER,
                phone TEXT NOT NULL,
                device_id TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'queued',
                simulation INTEGER NOT NULL DEFAULT 1,
                duration_sec INTEGER DEFAULT 0,
                transcript_json TEXT DEFAULT '[]',
                error_message TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY(campaign_id) REFERENCES campaigns(id) ON DELETE SET NULL,
                FOREIGN KEY(customer_id) REFERENCES customers(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                encrypted INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor TEXT NOT NULL,
                action TEXT NOT NULL,
                target TEXT DEFAULT '',
                details TEXT DEFAULT '',
                ip_address TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )

        existing = conn.execute("SELECT id FROM users WHERE email = ?", (admin_email,)).fetchone()
        if not existing:
            conn.execute(
                "INSERT INTO users (email, password_hash, role, created_at) VALUES (?, ?, 'admin', ?)",
                (admin_email, pwd_context.hash(admin_password), utcnow()),
            )


def log_audit(
    conn: sqlite3.Connection,
    actor: str,
    action: str,
    target: str = "",
    details: str = "",
    ip_address: str = "",
) -> None:
    conn.execute(
        "INSERT INTO audit_logs (actor, action, target, details, ip_address, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (actor, action, target, details, ip_address, utcnow()),
    )


def rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]

