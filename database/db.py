"""
SQLite database layer and idempotent CSV-to-SQLite migration for MediAI.
"""

from __future__ import annotations

from datetime import datetime
import hmac
import json
import os
import re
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


def _seed_demo_data(conn: sqlite3.Connection) -> None:
    """Guarantee Demo Admin, Demo Patient 1690, sample trend predictions, and starter 7-day care plan on fresh DBs."""
    conn.execute(
        "INSERT OR IGNORE INTO users (username, password_hash, name) VALUES (?, ?, ?)",
        ("admin", generate_password_hash("admin123"), "Administrator"),
    )

    conn.execute(
        """
        INSERT OR IGNORE INTO patients
            (patient_id, name, age, gender, blood_group, contact, city_village, medical_history)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "1690",
            "Santosh",
            19,
            "Male",
            "O+",
            encrypt_pii("9063390777"),
            "Alamuru",
            encrypt_pii("Mild Seasonal Asthma"),
        ),
    )

    pred_count = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE patient_id = ?", ("1690",)
    ).fetchone()[0]
    if pred_count == 0:
        sample_predictions = [
            (
                "1690",
                "Healthy",
                94.0,
                "Age:19, BMI:23.8, BP:118/78, Gluc:92, Chol:176, Smoke:Never, Alc:None, Act:Moderate, Diet:Good, Sleep:7.5",
                "2026-09-15 09:30:00",
            ),
            (
                "1690",
                "Healthy",
                88.5,
                "Age:19, BMI:24.4, BP:122/80, Gluc:98, Chol:184, Smoke:Never, Alc:None, Act:Moderate, Diet:Good, Sleep:7.0",
                "2026-10-15 10:15:00",
            ),
            (
                "1690",
                "Asthma",
                62.0,
                "Age:19, BMI:25.0, BP:124/82, Gluc:104, Chol:196, Smoke:Never, Alc:None, Act:Low, Diet:Average, Sleep:6.5",
                "2026-11-15 11:00:00",
            ),
            (
                "1690",
                "Asthma",
                60.0,
                "Age:19, BMI:25.0, BP:120/80, Gluc:100, Chol:200, Smoke:Never, Alc:None, Act:Low, Diet:Good, Sleep:7.0",
                "2026-12-10 09:45:00",
            ),
        ]
        conn.executemany(
            """
            INSERT INTO predictions (patient_id, disease, risk_score, inputs_json, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            sample_predictions,
        )

    plan_count = conn.execute(
        "SELECT COUNT(*) FROM care_plans WHERE patient_id = ?", ("1690",)
    ).fetchone()[0]
    if plan_count == 0:
        starter_plan = {
            "days": [
                {"day": 1, "diet_tip": "Warm turmeric ginger infusion & light idli breakfast.", "activity_goal": "20-min brisk morning walk in clean air.", "habit_focus": "Avoid smoky/dusty outdoor areas."},
                {"day": 2, "diet_tip": "Include guava/citrus vitamin-C fruits with lunch.", "activity_goal": "10 mins pranayama / deep nasal breathing.", "habit_focus": "Drink 8 glasses of warm water."},
                {"day": 3, "diet_tip": "Millet pongal or vegetable dalia dinner before 8 PM.", "activity_goal": "25-min moderate walk.", "habit_focus": "Keep rescue inhaler accessible."},
                {"day": 4, "diet_tip": "Home-cooked moong dal khichdi & greens; skip iced drinks.", "activity_goal": "15-min gentle stretching & yoga.", "habit_focus": "Sleep 7.5 hours continuously."},
                {"day": 5, "diet_tip": "Balanced rice, sambar, and sautéed greens.", "activity_goal": "25-min indoor or park walk.", "habit_focus": "Ventilate bedroom cleanly."},
                {"day": 6, "diet_tip": "Warm rasam, roasted vegetables, and curd at lunch.", "activity_goal": "20-min brisk walk + breathing drills.", "habit_focus": "Wash pillow covers cleanly."},
                {"day": 7, "diet_tip": "Light freshly prepared tiffin & seasonal fruit.", "activity_goal": "30-min outdoor stroll & weekly review.", "habit_focus": "Log breathing & sleep checkup."},
            ],
            "source": "demo_seed_plan",
        }
        conn.execute(
            """
            INSERT INTO care_plans (patient_id, condition_focus, plan_json, completed_days_json)
            VALUES (?, ?, ?, ?)
            """,
            ("1690", "Asthma", json.dumps(starter_plan), json.dumps([1, 2])),
        )


def init_db(db_path: str | None = None, migrate_csv: bool = True) -> None:
    """Create schema if missing, idempotently import legacy CSV records, and ensure demo seed records."""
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
        _seed_demo_data(conn)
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


def save_care_plan(
    patient_id: Any,
    condition_focus: str,
    plan_dict: dict[str, Any],
) -> dict[str, Any]:
    """Persist a 7-day personalized care plan for a patient and return it."""
    pid = _clean_id(patient_id)
    plan_json = json.dumps(plan_dict, ensure_ascii=False)
    conn = get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO care_plans (patient_id, condition_focus, plan_json, completed_days_json)
            VALUES (?, ?, ?, ?)
            """,
            (pid, str(condition_focus or "Healthy").strip(), plan_json, "[]"),
        )
        conn.commit()
        plan_id = int(cur.lastrowid)
        return {
            "id": plan_id,
            "patient_id": pid,
            "condition_focus": str(condition_focus or "Healthy").strip(),
            "plan": plan_dict,
            "completed_days": [],
        }
    finally:
        conn.close()


def get_latest_care_plan(patient_id: Any) -> dict[str, Any] | None:
    """Retrieve the most recent 7-day care plan for a patient."""
    pid = _clean_id(patient_id)
    if not pid:
        return None
    conn = get_connection()
    try:
        row = conn.execute(
            """
            SELECT id, patient_id, condition_focus, plan_json, completed_days_json, created_at
            FROM care_plans
            WHERE patient_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (pid,),
        ).fetchone()
        if row is None:
            return None

        try:
            plan_data = json.loads(row["plan_json"] or "{}")
        except json.JSONDecodeError:
            plan_data = {}
        try:
            completed = json.loads(row["completed_days_json"] or "[]")
        except json.JSONDecodeError:
            completed = []

        return {
            "id": row["id"],
            "patient_id": row["patient_id"],
            "condition_focus": row["condition_focus"],
            "plan": plan_data,
            "completed_days": sorted({int(d) for d in completed if 1 <= int(d) <= 7}),
            "created_at": row["created_at"],
        }
    finally:
        conn.close()


def toggle_care_plan_day(plan_id: int, day_number: int) -> list[int] | None:
    """Toggle completion status for a specific day (1..7) on a saved care plan."""
    day = int(day_number)
    if day < 1 or day > 7:
        raise ValueError("day_number must be between 1 and 7.")

    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT completed_days_json FROM care_plans WHERE id = ?",
            (int(plan_id),),
        ).fetchone()
        if row is None:
            return None

        try:
            current = {int(d) for d in json.loads(row["completed_days_json"] or "[]") if 1 <= int(d) <= 7}
        except json.JSONDecodeError:
            current = set()

        if day in current:
            current.remove(day)
        else:
            current.add(day)

        updated = sorted(current)
        conn.execute(
            "UPDATE care_plans SET completed_days_json = ? WHERE id = ?",
            (json.dumps(updated), int(plan_id)),
        )
        conn.commit()
        return updated
    finally:
        conn.close()


def _parse_inputs_metrics(inputs_text: str) -> dict[str, float | None]:
    """Parse Glucose, BP Systolic, and BMI from either JSON or key:value inputs_json."""
    metrics: dict[str, float | None] = {"glucose": None, "bp_sys": None, "bmi": None}
    raw = str(inputs_text or "").strip()
    if not raw:
        return metrics

    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                for src, dst in (
                    ("Glucose_Fasting_mg_dL", "glucose"),
                    ("glucose", "glucose"),
                    ("BloodPressure_Systolic", "bp_sys"),
                    ("bp_sys", "bp_sys"),
                    ("BMI", "bmi"),
                    ("bmi", "bmi"),
                ):
                    if obj.get(src) is not None and metrics[dst] is None:
                        metrics[dst] = float(obj[src])
                return metrics
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    g_m = re.search(r"Gluc(?:ose_Fasting_mg_dL)?:\s*([\d.]+)", raw, re.IGNORECASE)
    if g_m:
        metrics["glucose"] = float(g_m.group(1))

    bp_m = re.search(r"BP:\s*([\d.]+)\s*/\s*[\d.]+", raw, re.IGNORECASE)
    if bp_m:
        metrics["bp_sys"] = float(bp_m.group(1))

    bmi_m = re.search(r"BMI:\s*([\d.]+)", raw, re.IGNORECASE)
    if bmi_m:
        metrics["bmi"] = float(bmi_m.group(1))

    return metrics


def _detect_series_trend(values: list[float], min_delta: float) -> str | None:
    """Return 'rising' or 'improving' if series shows a steady change >= min_delta."""
    if len(values) < 2:
        return None
    delta = values[-1] - values[0]
    if delta >= min_delta and all(values[i] <= values[i + 1] for i in range(len(values) - 1)):
        return "rising"
    if delta <= -min_delta and all(values[i] >= values[i + 1] for i in range(len(values) - 1)):
        return "improving"
    if delta >= min_delta * 1.5:
        return "rising"
    if delta <= -min_delta * 1.5:
        return "improving"
    return None


def analyze_patient_trends(patient_id: Any) -> dict[str, Any]:
    """Inspect a patient's last 3-5 predictions and emit actionable vital/risk trend alerts."""
    pid = _clean_id(patient_id)
    if not pid:
        return {"has_trends": False, "alerts": [], "summary": "", "summary_te": ""}

    conn = get_connection()
    try:
        rows = conn.execute(
            """
            SELECT disease, risk_score, inputs_json, created_at
            FROM predictions
            WHERE patient_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT 5
            """,
            (pid,),
        ).fetchall()
    finally:
        conn.close()

    if len(rows) < 2:
        return {
            "has_trends": False,
            "alerts": [],
            "summary": "Complete at least 2 health checkups to unlock personalized trend tracking.",
            "summary_te": "మీ ఆరోగ్య మార్పులను గమనించడానికి కనీసం 2 పరీక్షలు పూర్తి చేయండి.",
        }

    chronological = list(reversed(rows))
    gluc_vals: list[float] = []
    bp_vals: list[float] = []
    bmi_vals: list[float] = []

    for r in chronological:
        m = _parse_inputs_metrics(r["inputs_json"] or "")
        if m["glucose"] is not None:
            gluc_vals.append(m["glucose"])
        if m["bp_sys"] is not None:
            bp_vals.append(m["bp_sys"])
        if m["bmi"] is not None:
            bmi_vals.append(m["bmi"])

    alerts: list[dict[str, str]] = []

    g_trend = _detect_series_trend(gluc_vals, min_delta=10.0)
    if g_trend == "rising" and gluc_vals[-1] >= 105:
        alerts.append(
            {
                "metric": "Fasting Sugar",
                "direction": "rising",
                "severity": "warning",
                "message": f"Rising Fasting Sugar: Increased steadily from {int(gluc_vals[0])} to {int(gluc_vals[-1])} mg/dL across your last {len(gluc_vals)} checkups.",
                "message_te": f"షుగర్ పెరుగుదల గమనిక: గత {len(gluc_vals)} పరీక్షల్లో ఖాళీ కడుపు షుగర్ {int(gluc_vals[0])} నుండి {int(gluc_vals[-1])} mg/dL కు పెరిగింది.",
            }
        )
    elif g_trend == "improving":
        alerts.append(
            {
                "metric": "Fasting Sugar",
                "direction": "improving",
                "severity": "success",
                "message": f"Improving Blood Sugar: Dropped from {int(gluc_vals[0])} to {int(gluc_vals[-1])} mg/dL across recent checkups.",
                "message_te": f"షుగర్ నియంత్రణ మెరుగుదల: గత పరీక్షల్లో షుగర్ {int(gluc_vals[0])} నుండి {int(gluc_vals[-1])} mg/dL కు తగ్గింది.",
            }
        )

    bp_trend = _detect_series_trend(bp_vals, min_delta=8.0)
    if bp_trend == "rising" and bp_vals[-1] >= 128:
        alerts.append(
            {
                "metric": "Upper BP",
                "direction": "rising",
                "severity": "warning",
                "message": f"Rising Blood Pressure: Upper BP moved from {int(bp_vals[0])} to {int(bp_vals[-1])} mmHg over your last {len(bp_vals)} checks.",
                "message_te": f"బీపీ పెరుగుదల గమనిక: పై బీపీ {int(bp_vals[0])} నుండి {int(bp_vals[-1])} mmHg కు పెరిగింది.",
            }
        )
    elif bp_trend == "improving":
        alerts.append(
            {
                "metric": "Upper BP",
                "direction": "improving",
                "severity": "success",
                "message": f"Improving Blood Pressure: Upper BP improved from {int(bp_vals[0])} to {int(bp_vals[-1])} mmHg.",
                "message_te": f"బీపీ మెరుగుదల: పై బీపీ {int(bp_vals[0])} నుండి {int(bp_vals[-1])} mmHg కు తగ్గింది.",
            }
        )

    bmi_trend = _detect_series_trend(bmi_vals, min_delta=1.0)
    if bmi_trend == "rising" and bmi_vals[-1] >= 25.0:
        alerts.append(
            {
                "metric": "BMI",
                "direction": "rising",
                "severity": "warning",
                "message": f"Gradual Weight / BMI Increase: BMI moved from {bmi_vals[0]:.1f} to {bmi_vals[-1]:.1f}.",
                "message_te": f"బరువు / BMI పెరుగుదల: BMI {bmi_vals[0]:.1f} నుండి {bmi_vals[-1]:.1f} కు పెరిగింది.",
            }
        )
    elif bmi_trend == "improving":
        alerts.append(
            {
                "metric": "BMI",
                "direction": "improving",
                "severity": "success",
                "message": f"Healthy BMI Progress: BMI improved from {bmi_vals[0]:.1f} to {bmi_vals[-1]:.1f}.",
                "message_te": f"బరువు తగ్గుదల మెరుగుదల: BMI {bmi_vals[0]:.1f} నుండి {bmi_vals[-1]:.1f} కు మెరుగైంది.",
            }
        )

    # Disease transition check
    if chronological[0]["disease"] != "Healthy" and chronological[-1]["disease"] == "Healthy":
        alerts.append(
            {
                "metric": "Overall Risk",
                "direction": "improving",
                "severity": "success",
                "message": f"Great progress! Your latest screening shifted from {chronological[0]['disease']} to Healthy.",
                "message_te": "చాలా మంచి పురోగతి! మీ తాజా ఫలితం సాధారణ ఆరోగ్య స్థితికి చేరుకుంది.",
            }
        )

    summary = (
        alerts[0]["message"]
        if alerts
        else f"Your vitals across the last {len(chronological)} checkups remain stable."
    )
    summary_te = (
        alerts[0]["message_te"]
        if alerts
        else f"గత {len(chronological)} పరీక్షల్లో మీ ఆరోగ్య విలువలు స్థిరంగా ఉన్నాయి."
    )

    return {
        "has_trends": bool(alerts),
        "alerts": alerts,
        "summary": summary,
        "summary_te": summary_te,
        "checkups_analyzed": len(chronological),
    }


def insert_clinical_review(
    patient_id: Any,
    session_ref: str,
    predicted_disease: str,
    confidence_score: float,
    flag_reason: str,
    sbar_dict: dict[str, Any] | None = None,
) -> int:
    """Insert a confidence-gated case into the HITL physician verification queue."""
    pid = _clean_id(patient_id) or None
    sbar_json = json.dumps(sbar_dict or {}, ensure_ascii=False, default=str)
    conn = get_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO clinical_reviews
                (patient_id, session_ref, predicted_disease, confidence_score, flag_reason, sbar_json, status)
            VALUES (?, ?, ?, ?, ?, ?, 'PENDING_REVIEW')
            """,
            (
                pid,
                str(session_ref or "GUEST").strip(),
                str(predicted_disease or "Unknown").strip(),
                float(confidence_score),
                str(flag_reason or "").strip(),
                sbar_json,
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def fetch_clinical_reviews(
    status: str | None = None, limit: int = 50
) -> list[dict[str, Any]]:
    """Fetch HITL clinical review queue records (pending first, newest first)."""
    conn = get_connection()
    try:
        if status:
            rows = conn.execute(
                """
                SELECT id, patient_id, session_ref, predicted_disease, confidence_score,
                       flag_reason, sbar_json, status, reviewer_notes, created_at
                FROM clinical_reviews
                WHERE status = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(status).strip(), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, patient_id, session_ref, predicted_disease, confidence_score,
                       flag_reason, sbar_json, status, reviewer_notes, created_at
                FROM clinical_reviews
                ORDER BY CASE WHEN status = 'PENDING_REVIEW' THEN 0 ELSE 1 END, id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for r in rows:
            try:
                sbar_data = json.loads(r["sbar_json"] or "{}")
            except json.JSONDecodeError:
                sbar_data = {}
            results.append(
                {
                    "id": r["id"],
                    "patient_id": r["patient_id"] or "Guest",
                    "session_ref": r["session_ref"] or "",
                    "predicted_disease": r["predicted_disease"] or "",
                    "confidence_score": r["confidence_score"],
                    "flag_reason": r["flag_reason"] or "",
                    "sbar": sbar_data,
                    "status": r["status"] or "PENDING_REVIEW",
                    "reviewer_notes": r["reviewer_notes"] or "",
                    "created_at": r["created_at"],
                }
            )
        return results
    finally:
        conn.close()


def resolve_clinical_review(
    review_id: int,
    status: str,
    reviewer_notes: str | None = None,
    override_disease: str | None = None,
) -> dict[str, Any] | None:
    """Approve or override a flagged clinical review case."""
    norm_status = str(status or "").strip().upper()
    if norm_status not in {"APPROVED", "OVERRIDDEN"}:
        raise ValueError("status must be 'APPROVED' or 'OVERRIDDEN'.")

    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT id, predicted_disease FROM clinical_reviews WHERE id = ?",
            (int(review_id),),
        ).fetchone()
        if row is None:
            return None

        final_disease = (
            str(override_disease).strip()
            if norm_status == "OVERRIDDEN" and override_disease
            else row["predicted_disease"]
        )
        conn.execute(
            """
            UPDATE clinical_reviews
            SET status = ?, reviewer_notes = ?, predicted_disease = ?
            WHERE id = ?
            """,
            (
                norm_status,
                str(reviewer_notes or "").strip(),
                final_disease,
                int(review_id),
            ),
        )
        conn.commit()
        updated = conn.execute(
            """
            SELECT id, patient_id, session_ref, predicted_disease, confidence_score,
                   flag_reason, status, reviewer_notes, created_at
            FROM clinical_reviews
            WHERE id = ?
            """,
            (int(review_id),),
        ).fetchone()
        return dict(updated) if updated else None
    finally:
        conn.close()
