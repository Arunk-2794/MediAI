"""
SQLite database layer and idempotent CSV-to-SQLite migration for MediAI.
"""

from __future__ import annotations

from datetime import datetime
import hmac
import os
import sqlite3
from typing import Any

import pandas as pd
from werkzeug.security import check_password_hash, generate_password_hash

from database.crypto import decrypt_pii, encrypt_pii, is_encrypted

DB_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(DB_DIR)
DB_PATH = os.environ.get("MEDIAI_DB_PATH") or os.path.join(DB_DIR, "mediai.db")
SCHEMA_PATH = os.path.join(DB_DIR, "schema.sql")
DATA_DIR = os.path.join(PROJECT_DIR, "data")


def get_db_path(db_path: str | None = None) -> str:
    """Resolve active SQLite database path, honoring MEDIAI_DB_PATH env override."""
    if db_path:
        return db_path
    env_path = os.environ.get("MEDIAI_DB_PATH", "").strip()
    return env_path or DB_PATH


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enforced and Row factory enabled."""
    target_path = get_db_path(db_path)
    parent_dir = os.path.dirname(os.path.abspath(target_path))
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    conn = sqlite3.connect(target_path, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def _clean_id(value: Any) -> str:
    return str(value or "").strip().removesuffix(".0")


def _parse_int_or_none(value: Any) -> int | None:
    txt = str(value or "").strip()
    if not txt:
        return None
    try:
        return int(float(txt))
    except ValueError:
        return None


def _migrate_users(conn: sqlite3.Connection) -> None:
    users_csv = os.path.join(DATA_DIR, "users.csv")
    if os.path.exists(users_csv):
        df = pd.read_csv(users_csv, dtype=str, keep_default_na=False)
        for _, row in df.iterrows():
            username = str(row.get("username", "")).strip()
            raw_password = str(row.get("password", "")).strip()
            name = str(row.get("name", "")).strip() or username
            if not username or not raw_password:
                continue
            pw_hash = (
                raw_password
                if raw_password.startswith(("scrypt:", "pbkdf2:"))
                else generate_password_hash(raw_password)
            )
            conn.execute(
                "INSERT OR IGNORE INTO users (username, password_hash, name) VALUES (?, ?, ?)",
                (username, pw_hash, name),
            )

    count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    if count == 0:
        conn.execute(
            "INSERT OR IGNORE INTO users (username, password_hash, name) VALUES (?, ?, ?)",
            ("admin", generate_password_hash("admin123"), "Administrator"),
        )


def _migrate_patients(conn: sqlite3.Connection) -> None:
    patients_csv = os.path.join(DATA_DIR, "patients.csv")
    if not os.path.exists(patients_csv):
        return

    df = pd.read_csv(patients_csv, dtype=str, keep_default_na=False)
    for _, row in df.iterrows():
        patient_id = _clean_id(row.get("Patient ID", ""))
        name = str(row.get("Name", "")).strip()
        if not patient_id or not name:
            continue

        conn.execute(
            """
            INSERT OR IGNORE INTO patients
                (patient_id, name, age, gender, blood_group, contact, city_village, medical_history)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient_id,
                name,
                _parse_int_or_none(row.get("Age", "")),
                str(row.get("Gender", "")).strip(),
                str(row.get("Blood Group", "")).strip(),
                encrypt_pii(_clean_id(row.get("Contact", ""))),
                str(row.get("City/Village", "")).strip(),
                encrypt_pii(str(row.get("Medical History", "")).strip()),
            ),
        )


def _encrypt_legacy_patient_rows(conn: sqlite3.Connection) -> None:
    """Encrypt any existing unencrypted contact/medical_history rows in patients."""
    rows = conn.execute(
        "SELECT patient_id, contact, medical_history FROM patients"
    ).fetchall()
    for row in rows:
        raw_contact = row["contact"] or ""
        raw_history = row["medical_history"] or ""
        if not is_encrypted(raw_contact) or not is_encrypted(raw_history):
            conn.execute(
                "UPDATE patients SET contact = ?, medical_history = ? WHERE patient_id = ?",
                (
                    encrypt_pii(_clean_id(raw_contact)) if not is_encrypted(raw_contact) else raw_contact,
                    encrypt_pii(raw_history) if not is_encrypted(raw_history) else raw_history,
                    row["patient_id"],
                ),
            )


def _migrate_history(conn: sqlite3.Connection) -> None:
    history_csv = os.path.join(DATA_DIR, "history.csv")
    if not os.path.exists(history_csv):
        return

    df = pd.read_csv(history_csv, dtype=str, keep_default_na=False)
    for _, row in df.iterrows():
        patient_id = _clean_id(row.get("Patient ID", ""))
        disease = str(row.get("Disease", "")).strip()
        if not patient_id or not disease:
            continue

        # Ensure FK parent exists before inserting
        parent = conn.execute(
            "SELECT 1 FROM patients WHERE patient_id = ?", (patient_id,)
        ).fetchone()
        if parent is None:
            continue

        try:
            risk_score = float(row.get("Risk Score", 0) or 0)
        except ValueError:
            risk_score = 0.0

        created_at = str(row.get("Date", "")).strip() or datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        inputs_json = str(row.get("Inputs", "")).strip()

        exists = conn.execute(
            """
            SELECT 1 FROM predictions
            WHERE patient_id = ? AND disease = ? AND risk_score = ? AND created_at = ?
            """,
            (patient_id, disease, risk_score, created_at),
        ).fetchone()
        if exists is None:
            conn.execute(
                """
                INSERT INTO predictions (patient_id, disease, risk_score, inputs_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (patient_id, disease, risk_score, inputs_json, created_at),
            )


def init_db(db_path: str | None = None, migrate_csv: bool = True) -> None:
    """Create schema if missing and idempotently import legacy CSV records."""
    with open(SCHEMA_PATH, "r", encoding="utf-8") as fh:
        schema_sql = fh.read()

    conn = get_connection(db_path)
    try:
        conn.executescript(schema_sql)
        conn.execute("PRAGMA foreign_keys = ON;")
        if migrate_csv:
            _migrate_users(conn)
            _migrate_patients(conn)
            _migrate_history(conn)
        _encrypt_legacy_patient_rows(conn)
        conn.commit()
    finally:
        conn.close()


def verify_user(username: str, password: str) -> str | None:
    """Authenticate an admin user using hashed password verification."""
    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT name, password_hash FROM users WHERE username = ?",
            (str(username or "").strip(),),
        ).fetchone()
        if row and check_password_hash(row["password_hash"], str(password or "")):
            return row["name"]
        return None
    finally:
        conn.close()


def _row_to_patient_dict(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "Patient ID": row["patient_id"],
        "Name": row["name"],
        "Age": row["age"] if row["age"] is not None else "",
        "Gender": row["gender"] or "",
        "Blood Group": row["blood_group"] or "",
        "Contact": decrypt_pii(row["contact"]),
        "City/Village": row["city_village"] or "",
        "Medical History": decrypt_pii(row["medical_history"]),
    }


def verify_patient(identifier: str, contact: str) -> dict[str, Any] | None:
    """Authenticate a patient by Patient ID or case-insensitive Name + decrypted Contact."""
    ident = _clean_id(identifier)
    phone = _clean_id(contact)
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT patient_id, name, age, gender, blood_group, contact, city_village, medical_history
            FROM patients
            WHERE patient_id = ? OR LOWER(name) = LOWER(?)
            """,
            (ident, ident),
        ).fetchall()
        for row in rows:
            decrypted_contact = _clean_id(decrypt_pii(row["contact"]))
            if phone and hmac.compare_digest(decrypted_contact, phone):
                return _row_to_patient_dict(row)
        return None
    finally:
        conn.close()


def fetch_all_patients() -> list[dict[str, Any]]:
    """Return all patients ordered by creation/ID."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT patient_id, name, age, gender, blood_group, contact, city_village, medical_history
            FROM patients
            ORDER BY created_at ASC, patient_id ASC
            """
        ).fetchall()
        return [_row_to_patient_dict(r) for r in rows]
    finally:
        conn.close()


def insert_patient(patient_data: dict[str, Any]) -> bool:
    """Insert a new patient record."""
    conn = get_connection()
    try:
        conn.execute(
            """
            INSERT INTO patients
                (patient_id, name, age, gender, blood_group, contact, city_village, medical_history)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                _clean_id(patient_data.get("Patient ID", "")),
                str(patient_data.get("Name", "")).strip(),
                _parse_int_or_none(patient_data.get("Age", "")),
                str(patient_data.get("Gender", "")).strip(),
                str(patient_data.get("Blood Group", "")).strip(),
                encrypt_pii(_clean_id(patient_data.get("Contact", ""))),
                str(patient_data.get("City/Village", "")).strip(),
                encrypt_pii(str(patient_data.get("Medical History", "")).strip()),
            ),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def fetch_patient_by_id(patient_id: Any) -> dict[str, Any] | None:
    """Fetch a single patient dictionary by Patient ID."""
    search_id = _clean_id(patient_id)
    if not search_id:
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT patient_id, name, age, gender, blood_group, contact, city_village, medical_history
            FROM patients
            WHERE patient_id = ?
            """,
            (search_id,),
        ).fetchone()
        return _row_to_patient_dict(row) if row else None
    finally:
        conn.close()


def delete_patient_by_id(patient_id: Any) -> bool:
    """Delete a patient (cascades to predictions)."""
    search_id = _clean_id(patient_id)
    conn = get_connection()
    try:
        cur = conn.execute("DELETE FROM patients WHERE patient_id = ?", (search_id,))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def insert_prediction(
    patient_id: Any,
    disease: str,
    risk_score: float,
    inputs_json: str | None = None,
    created_at: str | None = None,
) -> int:
    """Insert a prediction record and return its inserted row ID."""
    ts = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO predictions (patient_id, disease, risk_score, inputs_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                _clean_id(patient_id),
                str(disease),
                float(risk_score),
                str(inputs_json) if inputs_json else "",
                ts,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def fetch_patient_predictions(patient_id: Any) -> list[dict[str, Any]]:
    """Retrieve chronological prediction history for a patient."""
    search_id = _clean_id(patient_id)
    if not search_id:
        return []
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, patient_id, disease, risk_score, inputs_json, created_at
            FROM predictions
            WHERE patient_id = ?
            ORDER BY created_at ASC, id ASC
            """,
            (search_id,),
        ).fetchall()
        return [
            {
                "id": r["id"],
                "Patient ID": r["patient_id"],
                "Disease": r["disease"],
                "Risk Score": r["risk_score"],
                "Date": r["created_at"],
                "Inputs": r["inputs_json"] or "",
            }
            for r in rows
        ]
    finally:
        conn.close()


def delete_prediction_by_id(prediction_id: int) -> bool:
    """Delete a single prediction row by primary key ID."""
    conn = get_connection()
    try:
        cur = conn.execute("DELETE FROM predictions WHERE id = ?", (int(prediction_id),))
        conn.commit()
        return cur.rowcount > 0
    finally:
        conn.close()


def log_audit_event(
    actor_type: str | None,
    actor_id: str | None,
    action: str,
    target_id: str | None = None,
    ip_address: str | None = None,
) -> int:
    """Append an immutable security audit log event to SQLite."""
    conn = get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO audit_logs (actor_type, actor_id, action, target_id, ip_address)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                str(actor_type or "").strip() or None,
                str(actor_id or "").strip() or None,
                str(action).strip(),
                str(target_id).strip() if target_id is not None else None,
                str(ip_address or "").strip() or None,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def fetch_audit_logs(limit: int = 50) -> list[dict[str, Any]]:
    """Return recent security audit log records (newest first)."""
    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, actor_type, actor_id, action, target_id, ip_address, created_at
            FROM audit_logs
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
