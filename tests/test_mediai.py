"""
Automated pytest suite for MediAI v2.0.
Runs against an isolated temporary SQLite database so production/local mediai.db is untouched.
"""

from __future__ import annotations

import io
import json
import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

from cryptography.fernet import Fernet
import pytest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


@pytest.fixture(scope="session")
def test_env(tmp_path_factory):
    """Configure isolated temp SQLite DB and Fernet key before importing app."""
    temp_dir = tmp_path_factory.mktemp("mediai_test_db")
    temp_db_path = str(temp_dir / "test_mediai.db")

    old_db_path = os.environ.get("MEDIAI_DB_PATH")
    old_enc_key = os.environ.get("MEDIAI_ENCRYPTION_KEY")

    os.environ["MEDIAI_DB_PATH"] = temp_db_path
    os.environ["MEDIAI_ENCRYPTION_KEY"] = Fernet.generate_key().decode("utf-8")

    import app as mediai_app
    from database.db import init_db

    init_db(temp_db_path)

    yield mediai_app, temp_db_path

    if old_db_path is None:
        os.environ.pop("MEDIAI_DB_PATH", None)
    else:
        os.environ["MEDIAI_DB_PATH"] = old_db_path

    if old_enc_key is None:
        os.environ.pop("MEDIAI_ENCRYPTION_KEY", None)
    else:
        os.environ["MEDIAI_ENCRYPTION_KEY"] = old_enc_key


@pytest.fixture()
def client(test_env):
    mediai_app, _ = test_env
    mediai_app.app.config["TESTING"] = True
    return mediai_app.app.test_client()


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.get_json() == {"status": "ok", "model_loaded": True}
    assert resp.headers.get("X-Content-Type-Options") == "nosniff"
    assert resp.headers.get("X-Frame-Options") == "SAMEORIGIN"


def test_api_predict_with_shap_and_none_categories(client):
    payload = {
        "age": 29,
        "gender": "Female",
        "bmi": 22.4,
        "bp_sys": 116,
        "bp_dia": 76,
        "glucose": 92,
        "chol": 175,
        "smoking": "Never",
        "alcohol": "None",
        "activity": "High",
        "diet": "Good",
        "sleep": 7.5,
        "family_history": "None",
    }
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()

    assert data["prediction"] == "Healthy"
    assert isinstance(data["class_probabilities"], dict)
    assert len(data["class_probabilities"]) == 8

    drivers = data.get("key_risk_drivers")
    assert isinstance(drivers, list) and len(drivers) == 4
    for d in drivers:
        assert {"feature", "label", "value", "impact", "direction"} <= set(d.keys())
        assert d["direction"] in {"increases_risk", "decreases_risk"}


def test_patient_registration_encryption_and_audit_logs(client, test_env):
    _, temp_db_path = test_env
    from database.db import fetch_audit_logs, get_connection
    import utils

    resp = client.post(
        "/register",
        data={
            "name": "Pytest Patient",
            "age": "41",
            "gender": "Male",
            "blood_group": "O+",
            "contact": "9876543210",
            "city_village": "Hyderabad",
        },
        follow_redirects=False,
    )
    assert resp.status_code == 302

    # Locate newly registered patient via decrypted utils helper
    patients_df = utils.get_patients()
    matched = patients_df[patients_df["Name"] == "Pytest Patient"]
    assert not matched.empty
    pid = str(matched.iloc[0]["Patient ID"])

    # Confirm helper returns decrypted contact
    patient_dict = utils.get_patient_by_id(pid)
    assert patient_dict is not None
    assert patient_dict["Contact"] == "9876543210"

    # Confirm raw SQLite row stores Fernet ciphertext (gAAAA...)
    conn = get_connection(temp_db_path)
    raw_row = conn.execute(
        "SELECT contact, medical_history FROM patients WHERE patient_id = ?", (pid,)
    ).fetchone()
    conn.close()
    assert raw_row is not None
    assert raw_row["contact"].startswith("gAAAA")
    assert raw_row["medical_history"].startswith("gAAAA")

    # Confirm audit log entry was recorded
    logs = fetch_audit_logs(limit=10)
    assert any(
        log["action"] == "PATIENT_REGISTERED" and log["target_id"] == pid for log in logs
    )


def test_analyze_report_vision_ocr_and_validation(client):
    import llm_assistant

    # Unsupported file extensions must be rejected with 400
    for bad_name in ("script.exe", "notes.txt"):
        resp_bad = client.post(
            "/api/analyze_report",
            data={"report_file": (io.BytesIO(b"invalid"), bad_name)},
            content_type="multipart/form-data",
        )
        assert resp_bad.status_code == 400

    mock_payload = json.dumps(
        {
            "extracted_vitals": {
                "age": 52,
                "gender": "Female",
                "bmi": 27.9,
                "bp_sys": 138,
                "bp_dia": 86,
                "glucose": 172,
                "chol": 238,
                "smoking": None,
                "alcohol": "None",
                "activity": None,
                "diet": None,
                "sleep": None,
                "family_history": "Diabetes",
            },
            "abnormal_markers": [
                {
                    "marker": "Fasting Glucose",
                    "value": "172 mg/dL",
                    "reference_range": "70 - 99 mg/dL",
                    "summary": "Elevated fasting glucose.",
                }
            ],
        }
    )

    class FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=mock_payload)

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    with patch.dict(os.environ, {"GEMINI_API_KEY": "pytest-mock-key"}, clear=False):
        with patch.object(llm_assistant.genai, "Client", FakeClient):
            resp_ok = client.post(
                "/api/analyze_report",
                data={"report_file": (io.BytesIO(b"fake png bytes"), "panel.png")},
                content_type="multipart/form-data",
            )

    assert resp_ok.status_code == 200
    body = resp_ok.get_json()
    assert body["extracted_vitals"]["glucose"] == 172
    assert body["extracted_vitals"]["alcohol"] == "None"
    assert len(body["abnormal_markers"]) == 1


def test_find_doctor_filtering(client):
    resp = client.post(
        "/find_doctor",
        data={"city": "Hyderabad", "specialization": "Cardiologist"},
    )
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Cardiologist" in html
    assert "Hyderabad" in html
    assert "Dr. " in html
