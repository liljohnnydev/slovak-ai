"""SQLite email-free passkey auth, chat persistence, and developer API keys for Štúr AI."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional


class SturStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=10.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL;")
        return con

    def _init_schema(self) -> None:
        with self._conn() as con:
            con.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    salt TEXT NOT NULL,
                    passkey_hash TEXT NOT NULL,
                    api_key TEXT UNIQUE,
                    created_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    expires_at INTEGER NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    model TEXT NOT NULL,
                    messages_json TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chats_user ON chats(user_id, updated_at DESC);
                """
            )

    @staticmethod
    def _hash_passkey(passkey: str, salt: str) -> str:
        dk = hashlib.pbkdf2_hmac("sha256", passkey.encode("utf-8"), salt.encode("utf-8"), 120_000)
        return dk.hex()

    def register(self, username: str, passkey: str) -> Dict[str, str]:
        uname = username.strip().lower()
        if len(uname) < 2 or len(uname) > 32 or not uname.replace("_", "").replace("-", "").isalnum():
            raise ValueError("Meno musí mať 2–32 znakov (písmená, čísla, _ alebo -).")
        if len(passkey) < 4:
            raise ValueError("Prístupový kľúč (passkey) musí mať aspoň 4 znaky.")

        uid = uuid.uuid4().hex
        salt = secrets.token_hex(16)
        phash = self._hash_passkey(passkey, salt)
        api_key = "sk-stur-" + secrets.token_urlsafe(24)
        token = secrets.token_urlsafe(32)
        now = int(time.time())
        try:
            with self._conn() as con:
                con.execute(
                    "INSERT INTO users(id, username, salt, passkey_hash, api_key, created_at) VALUES(?,?,?,?,?,?)",
                    (uid, uname, salt, phash, api_key, now),
                )
                con.execute(
                    "INSERT INTO sessions(token, user_id, expires_at) VALUES(?,?,?)",
                    (token, uid, now + 30 * 86400),
                )
        except sqlite3.IntegrityError:
            raise ValueError("Používateľské meno je už obsadené.")
        return {"token": token, "username": uname, "api_key": api_key}

    def login(self, username: str, passkey: str) -> Dict[str, str]:
        uname = username.strip().lower()
        with self._conn() as con:
            row = con.execute("SELECT id, username, salt, passkey_hash, api_key FROM users WHERE username = ?", (uname,)).fetchone()
            if not row:
                raise ValueError("Nesprávne meno alebo prístupový kľúč.")
            cand = self._hash_passkey(passkey, row["salt"])
            if not hmac.compare_digest(cand, row["passkey_hash"]):
                raise ValueError("Nesprávne meno alebo prístupový kľúč.")
            token = secrets.token_urlsafe(32)
            now = int(time.time())
            con.execute("INSERT INTO sessions(token, user_id, expires_at) VALUES(?,?,?)", (token, row["id"], now + 30 * 86400))
            return {"token": token, "username": row["username"], "api_key": row["api_key"] or ""}

    def get_user_by_token(self, token: Optional[str]) -> Optional[dict]:
        if not token:
            return None
        now = int(time.time())
        with self._conn() as con:
            row = con.execute(
                """
                SELECT u.id, u.username, u.api_key
                FROM sessions s JOIN users u ON s.user_id = u.id
                WHERE s.token = ? AND s.expires_at > ?
                """,
                (token, now),
            ).fetchone()
            return dict(row) if row else None

    def get_user_by_apikey(self, api_key: Optional[str]) -> Optional[dict]:
        if not api_key:
            return None
        with self._conn() as con:
            row = con.execute("SELECT id, username FROM users WHERE api_key = ?", (api_key.strip(),)).fetchone()
            return dict(row) if row else None

    def rotate_apikey(self, user_id: str) -> str:
        new_key = "sk-stur-" + secrets.token_urlsafe(24)
        with self._conn() as con:
            con.execute("UPDATE users SET api_key = ? WHERE id = ?", (new_key, user_id))
        return new_key

    def logout(self, token: Optional[str]) -> None:
        if not token:
            return
        with self._conn() as con:
            con.execute("DELETE FROM sessions WHERE token = ?", (token,))

    def list_chats(self, user_id: str) -> List[dict]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT id, title, model, updated_at FROM chats WHERE user_id = ? ORDER BY updated_at DESC LIMIT 60",
                (user_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_chat(self, user_id: str, chat_id: str) -> Optional[dict]:
        with self._conn() as con:
            row = con.execute(
                "SELECT id, title, model, messages_json, updated_at FROM chats WHERE id = ? AND user_id = ?",
                (chat_id, user_id),
            ).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "title": row["title"],
                "model": row["model"],
                "messages": json.loads(row["messages_json"]),
                "updated_at": row["updated_at"],
            }

    def save_chat(self, user_id: str, chat_id: Optional[str], title: str, model: str, messages: List[dict]) -> dict:
        cid = chat_id or uuid.uuid4().hex[:16]
        now = int(time.time())
        clean_title = (title or "Nový rozhovor").strip()[:80]
        payload = json.dumps(messages[-40:], ensure_ascii=False)
        with self._conn() as con:
            con.execute(
                """
                INSERT INTO chats(id, user_id, title, model, messages_json, updated_at)
                VALUES(?,?,?,?,?,?)
                ON CONFLICT(id) DO UPDATE SET title=excluded.title, model=excluded.model, messages_json=excluded.messages_json, updated_at=excluded.updated_at
                WHERE chats.user_id = excluded.user_id
                """,
                (cid, user_id, clean_title, model, payload, now),
            )
        return {"id": cid, "title": clean_title, "model": model, "updated_at": now}

    def delete_chat(self, user_id: str, chat_id: str) -> bool:
        with self._conn() as con:
            cur = con.execute("DELETE FROM chats WHERE id = ? AND user_id = ?", (chat_id, user_id))
            return cur.rowcount > 0
