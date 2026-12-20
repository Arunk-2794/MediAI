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
            resp_blob = client.post(
                "/api/analyze_report",
                data={"report_file": (io.BytesIO(b"fake jpg bytes"), "camera_blob", "image/jpeg; charset=binary")},
                content_type="multipart/form-data",
            )

    assert resp_ok.status_code == 200
    assert resp_blob.status_code == 200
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


def test_scan_medicine_with_kidney_interaction_warning(client):
    import llm_assistant
    from database.db import fetch_audit_logs

    # Invalid file type rejected with 400
    resp_bad = client.post(
        "/api/scan_medicine",
        data={"medicine_file": (io.BytesIO(b"bad"), "rx.txt")},
        content_type="multipart/form-data",
    )
    assert resp_bad.status_code == 400

    # Set KidneyDisease risk in session
    with client.session_transaction() as sess:
        sess["latest_ml"] = {"label": "KidneyDisease", "score": 82.0}

    mock_med_json = json.dumps(
        {
            "medicines": [
                {
                    "name": "Brufen 400",
                    "generic_salt": "Ibuprofen 400mg",
                    "purpose": "Reduces pain, fever, and inflammation.",
                    "dosage_schedule": "1 tablet twice daily",
                    "food_instruction": "After food",
                    "common_side_effects": ["Stomach acidity", "Nausea"],
                }
            ],
            "interaction_warnings": [],
            "pharmacist_note": "Confirm dosage with your doctor.",
        }
    )

    class FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=mock_med_json)

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    with patch.dict(os.environ, {"GEMINI_API_KEY": "pytest-mock-key"}, clear=False):
        with patch.object(llm_assistant.genai, "Client", FakeClient):
            resp_ok = client.post(
                "/api/scan_medicine",
                data={
                    "medicine_file": (io.BytesIO(b"fake strip img"), "ibuprofen.png"),
                    "language": "en",
                },
                content_type="multipart/form-data",
            )

    assert resp_ok.status_code == 200
    body = resp_ok.get_json()
    assert len(body["medicines"]) == 1
    assert body["medicines"][0]["name"] == "Brufen 400"
    assert body["medicines"][0]["food_instruction"] == "After food"
    assert any("Kidney" in w or "NSAID" in w for w in body["interaction_warnings"])

    logs = fetch_audit_logs(limit=10)
    assert any(log["action"] == "SCAN_MEDICINE" and log["target_id"] == "ibuprofen.png" for log in logs)


def test_longitudinal_trends_and_care_plan_persistence(client):
    from database.db import (
        analyze_patient_trends,
        get_latest_care_plan,
        insert_patient,
        insert_prediction,
        toggle_care_plan_day,
    )

    pid = "7777"
    insert_patient(
        {
            "Patient ID": pid,
            "Name": "Trend Elder",
            "Age": 62,
            "Gender": "Male",
            "Blood Group": "B+",
            "Contact": "9888777666",
            "City/Village": "Vijayawada",
            "Medical History": "Diabetes",
        }
    )

    # Insert 3 rising glucose checkups
    insert_prediction(pid, "Healthy", 68.0, inputs_json="Age:62, BMI:26.0, BP:126/82, Gluc:115", created_at="2026-10-01 09:00:00")
    insert_prediction(pid, "Diabetes", 55.0, inputs_json="Age:62, BMI:26.5, BP:130/84, Gluc:148", created_at="2026-11-01 09:00:00")
    insert_prediction(pid, "Diabetes", 74.0, inputs_json="Age:62, BMI:27.2, BP:132/86, Gluc:186", created_at="2026-12-01 09:00:00")

    trends = analyze_patient_trends(pid)
    assert trends["has_trends"] is True
    assert any(
        a["metric"] == "Fasting Sugar" and a["direction"] == "rising"
        for a in trends["alerts"]
    ), trends

    # Log in as patient 7777 and generate + toggle 7-day care plan via API
    login_resp = client.post(
        "/login",
        data={"username": pid, "password": "9888777666", "usertype": "patient"},
        follow_redirects=False,
    )
    assert login_resp.status_code == 302

    gen_resp = client.post(
        "/api/care_plan/generate",
        json={"disease": "Diabetes", "language": "en"},
    )
    assert gen_resp.status_code == 200
    gen_data = gen_resp.get_json()
    assert gen_data["saved"] is True
    plan_id = gen_data["plan_id"]
    assert len(gen_data["days"]) == 7

    # Toggle Day 1 and Day 3 on
    t1 = client.post("/api/care_plan/toggle_day", json={"plan_id": plan_id, "day": 1})
    assert t1.status_code == 200 and t1.get_json()["completed_days"] == [1]
    t3 = client.post("/api/care_plan/toggle_day", json={"plan_id": plan_id, "day": 3})
    assert t3.status_code == 200 and t3.get_json()["completed_days"] == [1, 3]

    # Toggle Day 1 back off via DB helper
    updated = toggle_care_plan_day(plan_id, 1)
    assert updated == [3]

    latest = get_latest_care_plan(pid)
    assert latest is not None and latest["completed_days"] == [3]

    # Confirm patient dashboard renders trend banner & 7-day checklist
    dash = client.get("/patient_dashboard")
    assert dash.status_code == 200
    dash_html = dash.get_data(as_text=True)
    assert "Health Trend Insights" in dash_html
    assert "Rising Fasting Sugar" in dash_html
    assert "7-Day Personalized Care Plan" in dash_html


def test_doctor_brief_sbar_and_audit_log(client):
    from database.db import fetch_audit_logs

    # Seed realistic session data (triage, ML + SHAP, scanned medicine, abnormal marker)
    with client.session_transaction() as sess:
        sess["extracted_symptoms"] = ["Fatigue", "Excessive Thirst"]
        sess["latest_urgency"] = "Moderate"
        sess["recommended_specialist"] = "Endocrinologist"
        sess["latest_ml"] = {"label": "Diabetes", "score": 76.0}
        sess["key_risk_drivers"] = [
            {
                "feature": "Glucose_Fasting_mg_dL",
                "label": "Fasting Sugar",
                "value": 182,
                "unit": "mg/dL",
                "impact": 0.24,
                "direction": "increases_risk",
            }
        ]
        sess["scanned_medicines"] = [
            {
                "name": "Glycomet 500",
                "generic_salt": "Metformin 500mg",
                "dosage_schedule": "1 tablet after breakfast",
                "food_instruction": "After food",
            }
        ]
        sess["abnormal_markers"] = [
            {
                "marker": "HbA1c",
                "value": "7.8%",
                "reference_range": "< 5.7%",
                "summary": "Indicates elevated 3-month blood sugar average.",
            }
        ]

    resp = client.get("/doctor_brief")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)

    for expected in (
        "Situation",
        "Background",
        "Assessment",
        "Recommendation",
        "Questions to Ask Your Doctor",
        "Glycomet 500",
        "HbA1c",
        "Fasting Sugar",
        "Endocrinologist",
    ):
        assert expected in html, f"Missing in SBAR Doctor Brief: {expected}"

    logs = fetch_audit_logs(limit=10)
    assert any(log["action"] == "GENERATE_DOCTOR_BRIEF" for log in logs)


def test_hitl_confidence_gate_and_review_queue(client):
    from database.db import fetch_audit_logs, fetch_clinical_reviews
    from ml.clinical_agent import evaluate_clinical_confidence

    # 1. Deterministic confidence gate checks
    flagged_low, reason_low = evaluate_clinical_confidence(
        {"prediction": "Diabetes", "probability": 0.62, "risk_score": 62.0}
    )
    assert flagged_low is True
    assert "0.70" in reason_low or "70%" in reason_low or "Confidence" in reason_low

    flagged_conflict, reason_conflict = evaluate_clinical_confidence(
        {"prediction": "Healthy", "probability": 0.91, "risk_score": 91.0},
        vitals={"bp_sys": 182, "bp_dia": 115, "glucose": 240},
        extracted_symptoms=["Chest Pain"],
    )
    assert flagged_conflict is True
    assert "Healthy" in reason_conflict

    # 2. Unauthorized guest cannot read/resolve physician queue
    unauth = client.get("/review_queue", headers={"Accept": "application/json"})
    assert unauth.status_code == 403

    # 3. Trigger /api/predict with uncertain / conflicting profile that queues HITL
    uncertain_payload = {
        "age": 54,
        "gender": "Male",
        "bmi": 28.5,
        "bp_sys": 146,
        "bp_dia": 92,
        "glucose": 134,
        "chol": 225,
        "smoking": "Former",
        "alcohol": "Moderate",
        "activity": "Low",
        "diet": "Average",
        "sleep": 5.5,
        "family_history": "Diabetes",
    }
    pred_resp = client.post("/api/predict", json=uncertain_payload)
    assert pred_resp.status_code == 200
    pred_data = pred_resp.get_json()
    assert "needs_physician_review" in pred_data

    # Also explicitly test queueing via /api/agent/consult when probability < 0.70
    with client.session_transaction() as sess:
        sess["extracted_symptoms"] = ["Chest Pain"]
    with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
        import app as mediai_app
        orig_runner = mediai_app.clinical_orchestrator._ml_runner
        mediai_app.clinical_orchestrator._ml_runner = lambda v: {
            "prediction": "Healthy",
            "probability": 0.58,
            "risk_score": 58.0,
            "class_probabilities": {"Healthy": 58.0, "HeartDisease": 42.0},
            "recommended_specialist": "General Physician",
            "key_risk_drivers": [],
        }
        try:
            agent_resp = client.post(
                "/api/agent/consult",
                json={
                    "message": "Check my borderline BP and sugar results.",
                    "vitals": uncertain_payload,
                    "language": "en",
                },
            )
        finally:
            mediai_app.clinical_orchestrator._ml_runner = orig_runner

    assert agent_resp.status_code == 200
    agent_data = agent_resp.get_json()
    assert agent_data["needs_physician_review"] is True
    review_id = agent_data["review_id"]
    assert isinstance(review_id, int)

    reviews = fetch_clinical_reviews(status="PENDING_REVIEW")
    assert any(r["id"] == review_id for r in reviews)

    # 4. Admin inspects queue and resolves review
    with client.session_transaction() as sess:
        sess["logged_in"] = True
        sess["usertype"] = "admin"
        sess["username"] = "admin"

    q_resp = client.get("/review_queue")
    assert q_resp.status_code == 200
    q_data = q_resp.get_json()
    assert any(r["id"] == review_id for r in q_data["reviews"])

    dash_resp = client.get("/dashboard")
    assert dash_resp.status_code == 200
    assert "Physician Verification Queue" in dash_resp.get_data(as_text=True)

    res_resp = client.post(
        f"/api/review_queue/{review_id}/resolve",
        json={"status": "OVERRIDDEN", "reviewer_notes": "Consult Cardiology", "override_disease": "HeartDisease"},
    )
    assert res_resp.status_code == 200
    resolved = res_resp.get_json()["review"]
    assert resolved["status"] == "OVERRIDDEN"
    assert resolved["predicted_disease"] == "HeartDisease"

    logs = fetch_audit_logs(limit=10)
    assert any(log["action"] == "RESOLVE_CLINICAL_REVIEW" for log in logs)


def test_agent_consult_multi_tool_execution(client):
    payload = {
        "message": "I have high fasting sugar and take Ibuprofen daily. Find a specialist and prepare my doctor brief.",
        "vitals": {
            "age": 58,
            "gender": "Male",
            "bmi": 30.2,
            "bp_sys": 152,
            "bp_dia": 96,
            "glucose": 195,
            "chol": 248,
            "smoking": "Never",
            "alcohol": "None",
            "activity": "Low",
            "diet": "Poor",
            "sleep": 6.0,
            "family_history": "Diabetes",
        },
        "medicines": ["Ibuprofen 400mg"],
        "language": "en",
    }

    with patch.dict(os.environ, {"GEMINI_API_KEY": ""}, clear=False):
        resp = client.post("/api/agent/consult", json=payload)

    assert resp.status_code == 200
    data = resp.get_json()
    assert data["source"] == "clinical_orchestrator_fallback"
    assert "summary" in data and data["summary"]
    assert data["prediction"]

    called_tools = [step["tool"] for step in data["agent_steps"]]
    assert "tool_run_ml_risk_assessment" in called_tools
    assert "tool_check_medication_safety" in called_tools
    assert "tool_match_specialist_doctor" in called_tools
    assert "tool_draft_sbar_brief" in called_tools

    assert len(data["matched_doctors"]) >= 1
    assert {"situation", "background", "assessment", "recommendation"} <= set(data["sbar"].keys())


def test_voice_consult_multimodal_extraction_and_sbar_merge(client):
    import llm_assistant
    from database.db import fetch_audit_logs

    # Unsupported audio/file format returns 400
    bad_resp = client.post(
        "/api/voice_consult",
        data={"audio_file": (io.BytesIO(b"bad"), "virus.exe")},
        content_type="multipart/form-data",
    )
    assert bad_resp.status_code == 400

    mock_voice_json = json.dumps(
        {
            "transcript": "I have felt mild dizziness and headache for two days, my BP was 150/95 and sugar is 210, taking Metformin 500mg.",
            "extracted_symptoms": ["Dizziness", "Headache"],
            "extracted_vitals": {
                "bp_sys": 150,
                "bp_dia": 95,
                "glucose": 210,
                "age": 56,
                "sleep": 6.0,
                "bmi": None,
                "chol": None,
            },
            "mentioned_medicines": ["Metformin 500mg"],
            "duration_and_severity": "2 days, moderate severity",
            "doctor_response": "I noted your BP 150/95 and sugar 210 mg/dL. Have you felt any chest discomfort or blurred vision?",
        }
    )

    class FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(text=mock_voice_json)

    class FakeClient:
        def __init__(self, api_key):
            self.models = FakeModels()

    with patch.dict(os.environ, {"GEMINI_API_KEY": "pytest-voice-key"}, clear=False):
        with patch.object(llm_assistant.genai, "Client", FakeClient):
            resp = client.post(
                "/api/voice_consult",
                data={
                    "audio_file": (io.BytesIO(b"RIFFfakewavaudio"), "blob", "audio/webm;codecs=opus"),
                    "language": "en",
                },
                content_type="multipart/form-data",
            )

    assert resp.status_code == 200
    body = resp.get_json()
    assert "Dizziness" in body["extracted_symptoms"]
    assert body["extracted_vitals"]["bp_sys"] == 150
    assert body["extracted_vitals"]["bp_dia"] == 95
    assert body["extracted_vitals"]["glucose"] == 210
    assert "Metformin 500mg" in body["mentioned_medicines"]
    assert body["emergency"] is False

    # Confirm session auto-populated /doctor_brief SBAR
    brief_resp = client.get("/doctor_brief")
    assert brief_resp.status_code == 200
    brief_html = brief_resp.get_data(as_text=True)
    assert "150/95" in brief_html
    assert "Metformin 500mg" in brief_html

    logs = fetch_audit_logs(limit=15)
    assert any(log["action"] == "VOICE_CONSULT" and log["target_id"] == "blob" for log in logs)


def test_fhir_r4_export_bundle_and_loinc_observations(client):
    from database.db import fetch_audit_logs, insert_patient, insert_prediction

    pid = "8899"
    insert_patient(
        {
            "Patient ID": pid,
            "Name": "FHIR Test Elder",
            "Age": 64,
            "Gender": "Female",
            "Blood Group": "A+",
            "Contact": "9123456789",
            "City/Village": "Hyderabad",
            "Medical History": "Hypertension",
        }
    )
    insert_prediction(
        pid,
        "Hypertension",
        81.5,
        inputs_json="Age:64, BMI:27.8, BP:158/96, Gluc:142, Chol:228, Smoke:Never, Alc:None, Act:Low, Diet:Average, Sleep:6.5",
        created_at="2026-12-10 10:00:00",
    )

    # Unauthorized export for specific patient ID must return 403
    unauth_resp = client.get(f"/api/export/fhir/{pid}")
    assert unauth_resp.status_code == 403

    # Logged-in admin export + Patient Dashboard button check
    with client.session_transaction() as sess:
        sess["logged_in"] = True
        sess["usertype"] = "admin"
        sess["username"] = "admin"

    dash_resp = client.get(f"/patient_records/{pid}")
    assert dash_resp.status_code == 200
    assert "Export HL7 FHIR R4 JSON" in dash_resp.get_data(as_text=True)

    fhir_resp = client.get(f"/api/export/fhir/{pid}")
    assert fhir_resp.status_code == 200
    assert "application/fhir+json" in fhir_resp.content_type
    assert f"mediai_fhir_bundle_{pid}.json" in fhir_resp.headers.get("Content-Disposition", "")

    bundle = json.loads(fhir_resp.get_data(as_text=True))
    assert bundle["resourceType"] == "Bundle"
    assert bundle["type"] == "collection"
    assert "timestamp" in bundle

    resources = [e["resource"] for e in bundle["entry"]]
    resource_types = [r["resourceType"] for r in resources]
    assert "Patient" in resource_types
    assert "Condition" in resource_types

    patient_res = next(r for r in resources if r["resourceType"] == "Patient")
    assert patient_res["id"] == pid
    assert patient_res["gender"] == "female"
    assert patient_res["address"][0]["city"] == "Hyderabad"

    obs_codes = {
        r["code"]["coding"][0]["code"]: r["valueQuantity"]["value"]
        for r in resources
        if r["resourceType"] == "Observation"
    }
    assert obs_codes["8480-6"] == 158.0  # Systolic BP
    assert obs_codes["8462-4"] == 96.0   # Diastolic BP
    assert obs_codes["1558-6"] == 142.0  # Fasting Glucose
    assert obs_codes["2093-3"] == 228.0  # Total Cholesterol
    assert obs_codes["39156-5"] == 27.8  # BMI

    # Guest session export with scanned meds also works
    with client.session_transaction() as sess:
        sess.clear()
        sess["scanned_medicines"] = [{"name": "Amlong 5", "generic_salt": "Amlodipine 5mg"}]
    guest_fhir = client.get("/api/export/fhir/guest")
    assert guest_fhir.status_code == 200
    guest_bundle = json.loads(guest_fhir.get_data(as_text=True))
    assert any(e["resource"]["resourceType"] == "MedicationStatement" for e in guest_bundle["entry"])

    logs = fetch_audit_logs(limit=15)
    assert any(log["action"] == "EXPORT_FHIR_BUNDLE" and log["target_id"] == pid for log in logs)
