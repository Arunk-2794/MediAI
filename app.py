from datetime import datetime
import json
import os
import re

from flask import Flask, Response, flash, jsonify, redirect, render_template, request, session, url_for
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
import joblib
import pandas as pd

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from database.db import init_db, log_audit_event
from llm_assistant import (
    analyze_prescription_or_medicine,
    analyze_symptoms,
    build_sbar_doctor_brief,
    detect_emergency_red_flags,
    extract_vitals_from_report,
    generate_seven_day_care_plan,
    get_specialist_for_disease,
    load_guidelines,
    process_ambient_voice_consult,
)
from ml.clinical_agent import ClinicalOrchestrator, evaluate_clinical_confidence
from ml.explainer import explain_prediction
from ml.fhir_exporter import build_fhir_r4_bundle
from utils import (
    add_patient as add_patient_data,
    analyze_patient_trends,
    fetch_clinical_reviews,
    get_doctor_search_options,
    get_latest_care_plan,
    get_patient_by_id,
    get_patient_history,
    get_patients,
    insert_clinical_review,
    login_patient,
    login_user,
    resolve_clinical_review,
    save_care_plan,
    save_prediction,
    search_doctors,
    toggle_care_plan_day,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.secret_key = (
    os.environ.get("SECRET_KEY")
    or os.environ.get("FLASK_SECRET_KEY")
    or os.urandom(24)
)

limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    storage_uri="memory://",
)


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


@app.errorhandler(429)
def handle_rate_limit_exceeded(e):
    if request.path.startswith("/api/"):
        return jsonify({
            "status": "error",
            "error": "Rate limit exceeded. Please wait and try again.",
            "message": "Rate limit exceeded. Please wait and try again.",
        }), 429
    flash("Too many requests. Please wait a moment and try again.", "danger")
    return render_template("login.html"), 429

# Initialize SQLite database & migrate any existing CSV records idempotently
init_db()

# --- Load Unified Model ---
unified_model = None
unified_scaler = None
unified_encoders = None


def load_models():
    global unified_model, unified_scaler, unified_encoders
    path_model = os.path.join(BASE_DIR, "models", "unified_model.pkl")
    path_scaler = os.path.join(BASE_DIR, "models", "unified_scaler.pkl")
    path_encoders = os.path.join(BASE_DIR, "models", "unified_encoders.pkl")

    if os.path.exists(path_model) and os.path.exists(path_scaler) and os.path.exists(path_encoders):
        unified_model = joblib.load(path_model)
        unified_scaler = joblib.load(path_scaler)
        unified_encoders = joblib.load(path_encoders)
        print("Unified Model Loaded Successfully (SHAP lazy-loaded on first prediction).")
    else:
        print("Unified Model not found. Please train models first.")


load_models()


# --- Shared Helpers ---

SPECIALIST_ALIASES = {
    "Endocrinologist": "General Physician",
    "Pulmonologist": "General Physician",
    "Gastroenterologist": "General Physician",
    "Nephrologist": "General Physician",
}


def _default_demo_chat():
    """Provide an initial structured triage example on first workspace visit."""
    guidelines = load_guidelines()
    disclaimer = guidelines.get(
        "standard_disclaimer",
        "MediAI provides informational clinical decision support and does not replace a licensed physician's diagnosis.",
    )
    now_str = datetime.now().strftime("%I:%M %p")
    return [
        {
            "role": "user",
            "content": "I have been feeling fatigue, a mild fever, and an intermittent cough since yesterday.",
            "timestamp": now_str,
        },
        {
            "role": "assistant",
            "analysis_text": (
                "Clinical Triage (Febrile & Systemic Viral Syndrome): Your reported fatigue, mild fever, "
                "and cough commonly align with an acute upper respiratory or viral syndrome. "
                "Maintain hydration, monitor body temperature every 6-8 hours, and consult a General Physician "
                "if fever persists beyond 3 days or breathing becomes labored."
            ),
            "extracted_symptoms": ["Fatigue", "Cough", "Mild Fever"],
            "urgency_level": "Low",
            "recommended_specialist": "General Physician",
            "preventive_guidance": [
                "Rest adequately and maintain oral hydration with water and electrolytes.",
                "Monitor temperature and pulse oximetry (seek urgent care if SpO2 < 94%).",
            ],
            "red_flags": [],
            "follow_up_questions": [
                "When did the fever start, and what is your highest recorded temperature?",
                "Are you experiencing any shortness of breath or chest tightness?",
            ],
            "disclaimer": disclaimer,
            "timestamp": now_str,
        },
    ]


def _parse_vitals_from_history(history_records):
    """Extract BP and Glucose from the latest patient history Inputs string."""
    vitals = {
        "bpm": 74,
        "bp_sys": 120,
        "bp_dia": 80,
        "bp": "120/80",
        "glucose": 98,
        "spo2": 98,
    }
    if not history_records:
        return vitals

    latest = history_records[-1]
    inputs_str = str(latest.get("Inputs", ""))

    bp_match = re.search(r"BP:\s*([\d.]+)\s*/\s*([\d.]+)", inputs_str)
    if bp_match:
        sys_val = int(float(bp_match.group(1)))
        dia_val = int(float(bp_match.group(2)))
        vitals["bp_sys"] = sys_val
        vitals["bp_dia"] = dia_val
        vitals["bp"] = f"{sys_val}/{dia_val}"

    gluc_match = re.search(r"Gluc:\s*([\d.]+)", inputs_str)
    if gluc_match:
        vitals["glucose"] = int(float(gluc_match.group(1)))

    return vitals


def _get_workspace_context():
    """Assemble patient/guest vitals, chat history, symptoms, and ML summary."""
    patient = None
    history = []
    patient_id = session.get("patient_id")

    if patient_id:
        patient = get_patient_by_id(patient_id)
        if patient is not None:
            history = get_patient_history(patient_id)

    vitals = session.get("latest_vitals") or _parse_vitals_from_history(history)

    latest_ml = session.get("latest_ml")
    if not latest_ml:
        if history:
            latest_rec = history[-1]
            latest_ml = {
                "label": latest_rec.get("Disease", "Healthy"),
                "score": round(float(latest_rec.get("Risk Score", 92.0)), 1),
            }
        else:
            latest_ml = {"label": "Healthy", "score": 92.0}

    chat_history = session.get("chat_history")
    if not chat_history:
        chat_history = _default_demo_chat()
        session["chat_history"] = chat_history

    extracted_symptoms = session.get("extracted_symptoms") or ["Fatigue", "Cough", "Mild Fever"]
    recommended_specialist = session.get("recommended_specialist") or "General Physician"
    latest_urgency = session.get("latest_urgency") or "Low"

    diagnostic_insights = session.get("diagnostic_insights") or {
        "symptom_pattern": {
            "label": ", ".join(extracted_symptoms[:3]),
            "weight": 78,
        },
        "clinical_context": {
            "label": "Febrile & Systemic Viral Syndrome",
            "weight": 84,
        },
        "risk_assessment": {
            "label": f"{latest_urgency} Priority",
            "urgency": latest_urgency,
            "weight": 34 if latest_ml["label"] == "Healthy" else int(min(95, latest_ml["score"])),
        },
    }

    return {
        "patient": patient,
        "history": history,
        "vitals": vitals,
        "latest_ml": latest_ml,
        "chat_history": chat_history,
        "extracted_symptoms": extracted_symptoms,
        "recommended_specialist": recommended_specialist,
        "latest_urgency": latest_urgency,
        "diagnostic_insights": diagnostic_insights,
        "key_risk_drivers": session.get("key_risk_drivers", []),
        "triage_context": session.get("triage_context", {}),
        "scanned_medicines": session.get("scanned_medicines", []),
        "medicine_warnings": session.get("medicine_warnings", []),
        "abnormal_markers": session.get("abnormal_markers", []),
        "appointments": session.get("appointments", []),
    }


def _safe_transform(name, val):
    if unified_encoders is None or name not in unified_encoders:
        return 0
    le = unified_encoders[name]
    if val in le.classes_:
        return int(le.transform([val])[0])
    if "None" in le.classes_:
        return int(le.transform(["None"])[0])
    return 0


def _resolve_family_history(family_history, glucose, bp_sys, chol):
    """Map UI-only 'Multiple' selection to a clinically aligned trained category."""
    if family_history != "Multiple":
        return family_history
    le = unified_encoders.get("FamilyHistory") if unified_encoders else None
    if le is not None and "Multiple" in le.classes_:
        return "Multiple"
    if glucose >= 126:
        return "Diabetes"
    if bp_sys >= 140:
        return "Hypertension"
    if chol >= 240:
        return "HeartDisease"
    return "Hypertension"


def _run_unified_prediction(data, auto_queue_review=True):
    """Execute the 13-feature unified Random Forest model on a dict/ImmutableMultiDict."""
    if unified_model is None or unified_scaler is None:
        raise RuntimeError("Unified Model not loaded.")

    age = float(data["age"])
    gender = data["gender"]
    bmi = float(data["bmi"])
    bp_sys = float(data["bp_sys"])
    bp_dia = float(data["bp_dia"])
    glucose = float(data["glucose"])
    chol = float(data["chol"])
    smoking = data["smoking"]
    alcohol = data["alcohol"]
    activity = data["activity"]
    diet = data["diet"]
    sleep = float(data["sleep"])
    family_history = _resolve_family_history(data["family_history"], glucose, bp_sys, chol)

    feature_cols = [
        "Age",
        "Gender",
        "BMI",
        "BloodPressure_Systolic",
        "BloodPressure_Diastolic",
        "Glucose_Fasting_mg_dL",
        "Cholesterol_Total_mg_dL",
        "Smoking",
        "AlcoholIntake",
        "PhysicalActivity",
        "DietQuality",
        "SleepHours",
        "FamilyHistory",
    ]
    features = pd.DataFrame(
        [[
            age,
            _safe_transform("Gender", gender),
            bmi,
            bp_sys,
            bp_dia,
            glucose,
            chol,
            _safe_transform("Smoking", smoking),
            _safe_transform("AlcoholIntake", alcohol),
            _safe_transform("PhysicalActivity", activity),
            _safe_transform("DietQuality", diet),
            sleep,
            _safe_transform("FamilyHistory", family_history),
        ]],
        columns=feature_cols,
    )

    features_scaled = unified_scaler.transform(features)
    prediction = str(unified_model.predict(features_scaled)[0])
    probabilities = unified_model.predict_proba(features_scaled)[0]
    classes = [str(c) for c in unified_model.classes_]
    class_probs = {cls: round(float(prob) * 100, 2) for cls, prob in zip(classes, probabilities)}
    max_prob = float(max(probabilities))
    risk_score = round(max_prob * 100, 2)

    raw_values = {
        "Age": int(age) if age.is_integer() else age,
        "Gender": gender,
        "BMI": round(bmi, 1),
        "BloodPressure_Systolic": int(bp_sys),
        "BloodPressure_Diastolic": int(bp_dia),
        "Glucose_Fasting_mg_dL": int(glucose),
        "Cholesterol_Total_mg_dL": int(chol),
        "Smoking": smoking,
        "AlcoholIntake": alcohol,
        "PhysicalActivity": activity,
        "DietQuality": diet,
        "SleepHours": sleep,
        "FamilyHistory": data["family_history"],
    }
    key_risk_drivers = explain_prediction(
        features_scaled, raw_values, feature_cols, classes, prediction, top_k=4, model=unified_model
    )

    recommended_specialist = get_specialist_for_disease(prediction)

    if session.get("usertype") == "patient" and session.get("patient_id"):
        input_details = (
            f"Age:{age}, BMI:{bmi}, BP:{bp_sys}/{bp_dia}, Gluc:{glucose}, "
            f"Chol:{chol}, Smoke:{smoking}, Alc:{alcohol}, Act:{activity}, "
            f"Diet:{diet}, Sleep:{sleep}"
        )
        save_prediction(session.get("patient_id"), prediction, risk_score, inputs=input_details)

    # Update workspace session telemetry & diagnostic weights
    urgency = "Low" if prediction == "Healthy" else ("High" if risk_score >= 65 else "Moderate")
    bp_str = f"{int(bp_sys)}/{int(bp_dia)}"
    existing_vitals = session.get("latest_vitals") or {"bpm": 74, "spo2": 98}
    session["latest_vitals"] = {
        "bpm": existing_vitals.get("bpm", 74),
        "spo2": existing_vitals.get("spo2", 98),
        "bp_sys": int(bp_sys),
        "bp_dia": int(bp_dia),
        "bp": bp_str,
        "glucose": int(glucose),
    }
    session["latest_ml"] = {"label": prediction, "score": risk_score}
    session["recommended_specialist"] = recommended_specialist
    session["latest_urgency"] = urgency

    diagnostic_insights = {
        "symptom_pattern": {
            "label": ", ".join(session.get("extracted_symptoms", ["Vitals & Labs"])[:3]),
            "weight": int(min(96, max(55, 55 + (10 if bp_sys >= 140 or glucose >= 126 else 0)))),
        },
        "clinical_context": {
            "label": f"13-Feature ML: {prediction}",
            "weight": int(round(risk_score)),
        },
        "risk_assessment": {
            "label": f"{prediction} ({risk_score}%)",
            "urgency": urgency,
            "weight": int(round(risk_score if prediction != "Healthy" else max(15, 100 - risk_score))),
        },
    }
    session["diagnostic_insights"] = diagnostic_insights
    session["key_risk_drivers"] = key_risk_drivers

    lang = "te" if str(data.get("language", "en")).lower().startswith("te") else "en"
    if prediction == "Healthy":
        traffic_light = "green"
        summary_text = (
            "మీ ఆరోగ్య సూచికలు సాధారణ స్థాయిలో ఉన్నాయి. మంచి ఆహారం, వ్యాయామం కొనసాగించండి."
            if lang == "te"
            else "Your health markers look healthy and balanced. Keep up your daily habits and regular checkups."
        )
    elif prediction in {"HeartDisease", "StrokeRisk", "KidneyDisease", "LiverDisease"} or risk_score >= 65:
        traffic_light = "red"
        summary_text = (
            f"మీ పరీక్షా విలువల ఆధారంగా {prediction} ప్రమాద సూచనలు కనిపిస్తున్నాయి. త్వరగా వైద్య నిపుణులను సంప్రదించండి."
            if lang == "te"
            else f"Your measurements show strong patterns linked to {prediction}. Please consult a specialist soon for a complete checkup."
        )
    else:
        traffic_light = "yellow"
        summary_text = (
            f"మీ పరీక్షా విలువల్లో {prediction} సంబంధిత మధ్యస్థ మార్పులు కనిపిస్తున్నాయి. వైద్య సలహా తీసుకోవడం మంచిది."
            if lang == "te"
            else f"Your values show moderate signs linked to {prediction}. A routine consultation with a doctor is recommended."
        )

    needs_physician_review, flag_reason = evaluate_clinical_confidence(
        {"prediction": prediction, "probability": max_prob, "risk_score": risk_score},
        vitals=raw_values,
        extracted_symptoms=session.get("extracted_symptoms"),
    )
    session["needs_physician_review"] = needs_physician_review
    session["flag_reason"] = flag_reason

    review_id = None
    if auto_queue_review and needs_physician_review:
        patient_id = session.get("patient_id") if session.get("usertype") == "patient" else None
        session_ref = f"PRED-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        ctx_snapshot = _get_workspace_context()
        sbar_snapshot = build_sbar_doctor_brief(
            ctx_snapshot,
            patient_profile=ctx_snapshot.get("patient"),
            language=lang,
        )
        review_id = insert_clinical_review(
            patient_id=patient_id,
            session_ref=session_ref,
            predicted_disease=prediction,
            confidence_score=max_prob,
            flag_reason=flag_reason or "Confidence threshold review",
            sbar_dict=sbar_snapshot,
        )
        session["latest_review_id"] = review_id

    return {
        "prediction": prediction,
        "probability": max_prob,
        "risk_score": risk_score,
        "class_probabilities": class_probs,
        "recommended_specialist": recommended_specialist,
        "diagnostic_insights": diagnostic_insights,
        "key_risk_drivers": key_risk_drivers,
        "traffic_light": traffic_light,
        "summary_text": summary_text,
        "language": lang,
        "needs_physician_review": needs_physician_review,
        "flag_reason": flag_reason,
        "review_id": review_id,
    }


clinical_orchestrator = ClinicalOrchestrator(
    lambda v: _run_unified_prediction(v, auto_queue_review=False)
)


def _compact_history_for_session(history_list):
    """Keep cookie session compact by retaining the most recent 4 turns."""
    trimmed = history_list[-4:]
    compact = []
    for item in trimmed:
        entry = dict(item)
        if "analysis_text" in entry and len(entry["analysis_text"]) > 480:
            entry["analysis_text"] = entry["analysis_text"][:477] + "..."
        if "preventive_guidance" in entry:
            entry["preventive_guidance"] = entry["preventive_guidance"][:2]
        if "follow_up_questions" in entry:
            entry["follow_up_questions"] = entry["follow_up_questions"][:2]
        compact.append(entry)
    return compact


# --- Routes ---


@app.route("/")
def home():
    ctx = _get_workspace_context()
    return render_template("index.html", active_tab="dashboard", **ctx)


@app.route("/api/chat", methods=["POST"])
@limiter.limit("20 per minute")
def api_chat():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    language = str(payload.get("language", "en")).strip().lower()
    reset_triage = bool(payload.get("reset_triage", False))
    if not message:
        return jsonify({"error": "Please enter a symptom description or question."}), 400

    if reset_triage:
        session.pop("triage_stage", None)
        session.pop("triage_context", None)

    current_stage = int(session.get("triage_stage", 1))
    current_triage_ctx = dict(session.get("triage_context") or {})

    ctx = _get_workspace_context()
    patient_context = {
        "vitals": ctx["vitals"],
        "latest_prediction": ctx["latest_ml"].get("label"),
        "risk_score": ctx["latest_ml"].get("score"),
    }

    result = analyze_symptoms(
        message,
        patient_context=patient_context,
        language=language,
        triage_stage=current_stage,
        triage_context=current_triage_ctx,
    )
    now_str = datetime.now().strftime("%I:%M %p")
    result["timestamp"] = now_str

    # Advance triage stage in session (1 -> 2 -> 3)
    effective_stage = int(result.get("triage_stage", current_stage))
    if result.get("emergency") or effective_stage >= 3:
        session["triage_stage"] = 3
    else:
        session["triage_stage"] = effective_stage + 1

    triage_ctx_out = dict(result.get("triage_context") or {})
    if len(str(triage_ctx_out.get("initial_complaint", ""))) > 140:
        triage_ctx_out["initial_complaint"] = triage_ctx_out["initial_complaint"][:140]
    session["triage_context"] = triage_ctx_out

    chat_history = list(ctx["chat_history"])
    chat_history.append({"role": "user", "content": message, "timestamp": now_str})
    chat_history.append(
        {
            "role": "assistant",
            "analysis_text": result["analysis_text"],
            "extracted_symptoms": result["extracted_symptoms"],
            "urgency_level": result["urgency_level"],
            "recommended_specialist": result["recommended_specialist"],
            "preventive_guidance": result.get("preventive_guidance", []),
            "red_flags": result.get("red_flags", []),
            "follow_up_questions": result.get("follow_up_questions", []),
            "disclaimer": result["disclaimer"],
            "timestamp": now_str,
        }
    )

    session["chat_history"] = _compact_history_for_session(chat_history)
    if result["extracted_symptoms"]:
        session["extracted_symptoms"] = result["extracted_symptoms"]
    session["recommended_specialist"] = result["recommended_specialist"]
    session["latest_urgency"] = result["urgency_level"]
    session["diagnostic_insights"] = result["diagnostic_insights"]

    return jsonify(result)


@app.route("/api/chat/reset", methods=["POST"])
def api_chat_reset():
    for key in (
        "chat_history",
        "extracted_symptoms",
        "recommended_specialist",
        "latest_urgency",
        "diagnostic_insights",
        "triage_stage",
        "triage_context",
    ):
        session.pop(key, None)
    return jsonify({"status": "reset"})


@app.route("/api/predict", methods=["POST"])
@limiter.limit("30 per minute")
def api_predict():
    if unified_model is None:
        return jsonify({"error": "Unified ML model is not loaded."}), 503

    data = request.get_json(silent=True)
    if not data:
        data = request.form

    required_fields = [
        "age",
        "gender",
        "bmi",
        "bp_sys",
        "bp_dia",
        "glucose",
        "chol",
        "smoking",
        "alcohol",
        "activity",
        "diet",
        "sleep",
        "family_history",
    ]
    missing = [f for f in required_fields if f not in data or str(data[f]).strip() == ""]
    if missing:
        return jsonify({"error": f"Missing required clinical fields: {', '.join(missing)}"}), 400

    try:
        result = _run_unified_prediction(data)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": f"Error processing prediction: {str(exc)}"}), 400


MAX_REPORT_BYTES = 5 * 1024 * 1024  # 5 MB in-memory limit
ALLOWED_REPORT_MIMES = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "pdf": "application/pdf",
}


ALLOWED_REPORT_MIME_SET = {"image/png", "image/jpeg", "image/webp", "application/pdf"}
REPORT_MIME_NORM = {"image/jpg": "image/jpeg"}


def _read_validated_upload(field_names):
    """Validate and read an uploaded image/PDF strictly in memory (<= 5 MB)."""
    uploaded = None
    for fname_key in field_names:
        if fname_key in request.files:
            uploaded = request.files[fname_key]
            break

    if uploaded is None:
        return None, None, None, (jsonify({"error": "No file found in upload."}), 400)

    filename = (uploaded.filename or "").strip() or "upload"
    raw_mime = (uploaded.mimetype or "").split(";")[0].strip().lower()
    raw_mime = REPORT_MIME_NORM.get(raw_mime, raw_mime)

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if raw_mime in ALLOWED_REPORT_MIME_SET and (not ext or ext in ALLOWED_REPORT_MIMES):
        mime_type = raw_mime
    elif ext in ALLOWED_REPORT_MIMES:
        mime_type = ALLOWED_REPORT_MIMES[ext]
    else:
        return None, None, None, (jsonify({"error": "Unsupported file type. Allowed: PNG, JPG, JPEG, WEBP, PDF."}), 400)

    file_bytes = uploaded.read(MAX_REPORT_BYTES + 1)
    if not file_bytes:
        return None, None, None, (jsonify({"error": "Uploaded file is empty."}), 400)
    if len(file_bytes) > MAX_REPORT_BYTES:
        return None, None, None, (jsonify({"error": "File exceeds the 5 MB size limit."}), 413)

    return filename, mime_type, file_bytes, None


@app.route("/api/analyze_report", methods=["POST"])
@limiter.limit("10 per minute")
def api_analyze_report():
    filename, mime_type, file_bytes, err_resp = _read_validated_upload(("report_file",))
    if err_resp is not None:
        return err_resp

    actor_type = session.get("usertype", "guest")
    actor_id = session.get("patient_id") or session.get("username") or "guest"
    log_audit_event(
        actor_type,
        str(actor_id),
        "ANALYZE_LAB_REPORT",
        target_id=filename,
        ip_address=request.remote_addr,
    )

    result = extract_vitals_from_report(file_bytes, mime_type)

    if "error" in result:
        status_code = int(result.pop("status_code", 422))
        return jsonify(result), status_code

    session["abnormal_markers"] = list(result.get("abnormal_markers", []))[:4]
    return jsonify(result), 200


@app.route("/api/scan_medicine", methods=["POST"])
@limiter.limit("10 per minute")
def api_scan_medicine():
    filename, mime_type, file_bytes, err_resp = _read_validated_upload(("medicine_file", "report_file"))
    if err_resp is not None:
        return err_resp

    language = str(request.form.get("language", "en")).strip().lower()
    ctx = _get_workspace_context()
    patient_obj = ctx.get("patient") or {}

    patient_context = {
        "latest_prediction": ctx["latest_ml"].get("label"),
        "latest_risk_score": ctx["latest_ml"].get("score"),
        "vitals": ctx["vitals"],
        "medical_history": patient_obj.get("Medical History", ""),
        "age": patient_obj.get("Age", ""),
        "gender": patient_obj.get("Gender", ""),
    }

    actor_type = session.get("usertype", "guest")
    actor_id = session.get("patient_id") or session.get("username") or "guest"
    log_audit_event(
        actor_type,
        str(actor_id),
        "SCAN_MEDICINE",
        target_id=filename,
        ip_address=request.remote_addr,
    )

    result = analyze_prescription_or_medicine(
        file_bytes,
        mime_type,
        patient_context=patient_context,
        language=language,
    )

    if "error" in result:
        status_code = int(result.pop("status_code", 422))
        return jsonify(result), status_code

    compact_meds = [
        {
            "name": m.get("name", ""),
            "generic_salt": m.get("generic_salt", ""),
            "dosage_schedule": m.get("dosage_schedule", ""),
            "food_instruction": m.get("food_instruction", ""),
        }
        for m in result.get("medicines", [])[:5]
    ]
    session["scanned_medicines"] = compact_meds
    session["medicine_warnings"] = list(result.get("interaction_warnings", []))[:4]
    return jsonify(result), 200


MAX_AUDIO_BYTES = 10 * 1024 * 1024  # 10 MB audio upload limit
ALLOWED_AUDIO_EXT_MIMES = {
    "webm": "audio/webm",
    "mp4": "audio/mp4",
    "m4a": "audio/mp4",
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
}
ALLOWED_AUDIO_MIME_SET = {"audio/webm", "audio/mp4", "audio/mpeg", "audio/wav", "audio/ogg"}
AUDIO_MIME_NORM = {
    "audio/mp3": "audio/mpeg",
    "audio/x-mpeg": "audio/mpeg",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/m4a": "audio/mp4",
    "audio/x-m4a": "audio/mp4",
    "audio/opus": "audio/ogg",
    "video/webm": "audio/webm",
}


def _read_validated_audio_upload():
    """Validate and read an uploaded audio recording in memory (<= 10 MB)."""
    uploaded = request.files.get("audio_file") or request.files.get("voice_file")
    if uploaded is None:
        return None, None, None, (jsonify({"error": "No audio recording found in upload."}), 400)

    filename = (uploaded.filename or "voice_consult.webm").strip()
    raw_mime = (uploaded.mimetype or "").split(";")[0].strip().lower()
    raw_mime = AUDIO_MIME_NORM.get(raw_mime, raw_mime)

    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if raw_mime in ALLOWED_AUDIO_MIME_SET:
        mime_type = raw_mime
    elif ext in ALLOWED_AUDIO_EXT_MIMES and raw_mime in ("", "application/octet-stream"):
        mime_type = ALLOWED_AUDIO_EXT_MIMES[ext]
    elif ext in ALLOWED_AUDIO_EXT_MIMES and raw_mime.startswith("audio/"):
        mime_type = ALLOWED_AUDIO_EXT_MIMES[ext]
    else:
        return None, None, None, (
            jsonify({
                "error": (
                    f"Unsupported audio format ({raw_mime or ext or 'unknown'}). "
                    "Allowed: audio/webm, audio/mp4, audio/mpeg, audio/wav, audio/ogg."
                )
            }),
            400,
        )

    audio_bytes = uploaded.read(MAX_AUDIO_BYTES + 1)
    if not audio_bytes:
        return None, None, None, (jsonify({"error": "Recorded audio is empty."}), 400)
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        return None, None, None, (jsonify({"error": "Audio recording exceeds 10 MB limit."}), 413)

    return filename, mime_type, audio_bytes, None


@app.route("/api/voice_consult", methods=["POST"])
@limiter.limit("10 per minute")
def api_voice_consult():
    filename, mime_type, audio_bytes, err_resp = _read_validated_audio_upload()
    if err_resp is not None:
        return err_resp

    language = str(request.form.get("language", "en")).strip().lower()
    actor_type = session.get("usertype", "guest")
    actor_id = session.get("patient_id") or session.get("username") or "guest"
    log_audit_event(
        actor_type,
        str(actor_id),
        "VOICE_CONSULT",
        target_id=filename,
        ip_address=request.remote_addr,
    )

    result = process_ambient_voice_consult(audio_bytes, mime_type, language=language)
    if "error" in result and result.get("status_code"):
        status_code = int(result.pop("status_code", 422))
        return jsonify(result), status_code

    transcript = result.get("transcript", "")
    ext_symptoms = list(result.get("extracted_symptoms") or [])
    ext_vitals = dict(result.get("extracted_vitals") or {})
    mentioned_meds = list(result.get("mentioned_medicines") or [])
    dur_sev = str(result.get("duration_and_severity") or "").strip()

    # Run deterministic emergency check on spoken transcript & spoken vitals
    emergency_hit = detect_emergency_red_flags(
        transcript,
        extracted_symptoms=ext_symptoms,
        vitals=ext_vitals,
        language=language,
    )

    if ext_symptoms:
        existing_syms = list(session.get("extracted_symptoms") or [])
        for s in ext_symptoms:
            if s not in existing_syms:
                existing_syms.append(s)
        session["extracted_symptoms"] = existing_syms[:8]

    # Merge any spoken vitals into session for SBAR / workspace continuity
    session_vitals = dict(session.get("latest_vitals") or {"bpm": 74, "spo2": 98, "bp": "120/80", "glucose": 96})
    if ext_vitals.get("bp_sys") is not None and ext_vitals.get("bp_dia") is not None:
        session_vitals["bp_sys"] = int(ext_vitals["bp_sys"])
        session_vitals["bp_dia"] = int(ext_vitals["bp_dia"])
        session_vitals["bp"] = f"{int(ext_vitals['bp_sys'])}/{int(ext_vitals['bp_dia'])}"
    if ext_vitals.get("glucose") is not None:
        session_vitals["glucose"] = int(ext_vitals["glucose"])
    session["latest_vitals"] = session_vitals

    # Merge mentioned medicines into session scanned_medicines for SBAR handoff
    if mentioned_meds:
        existing_meds = list(session.get("scanned_medicines") or [])
        existing_names = {str(m.get("name", "")).lower() for m in existing_meds}
        for med_name in mentioned_meds:
            if med_name.lower() not in existing_names:
                existing_meds.append({
                    "name": med_name,
                    "generic_salt": med_name,
                    "dosage_schedule": "Mentioned during voice consult",
                    "food_instruction": "Verify with doctor",
                })
                existing_names.add(med_name.lower())
        session["scanned_medicines"] = existing_meds[:6]

    triage_ctx = dict(session.get("triage_context") or {})
    if transcript and not transcript.startswith("[Voice audio uploaded"):
        triage_ctx["initial_complaint"] = transcript[:180]
    if dur_sev:
        triage_ctx["onset_duration"] = dur_sev[:120]
    if ext_symptoms:
        triage_ctx["associated_symptoms"] = session.get("extracted_symptoms", ext_symptoms)[:8]
    session["triage_context"] = triage_ctx

    if emergency_hit:
        result["emergency"] = True
        result["urgency"] = "CRITICAL"
        result["urgency_level"] = "Emergency"
        result["helpline"] = emergency_hit.get("helpline", "108")
        result["emergency_message"] = emergency_hit.get("analysis_text")
        result["recommended_specialist"] = emergency_hit.get("recommended_specialist", "Cardiologist")
        session["latest_urgency"] = "Emergency"
        session["recommended_specialist"] = result["recommended_specialist"]
    else:
        result["emergency"] = False
        result["urgency"] = "MODERATE" if ext_symptoms else "LOW"
        if result.get("recommended_specialist"):
            session["recommended_specialist"] = result["recommended_specialist"]

    return jsonify(result), 200


@app.route("/api/agent/consult", methods=["POST"])
@limiter.limit("15 per minute")
def api_agent_consult():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    vitals = payload.get("vitals")
    medicines = payload.get("medicines")
    city = payload.get("city")
    language = str(payload.get("language", "en")).strip().lower()

    if not message and not vitals and not medicines:
        return jsonify({
            "error": "Please provide a clinical question, vitals, or medicines for the AI agent."
        }), 400

    ctx = _get_workspace_context()
    patient_obj = ctx.get("patient")
    patient_id = patient_obj.get("Patient ID") if patient_obj else None
    trend_alerts = analyze_patient_trends(patient_id) if patient_id else None
    care_plan = (
        get_latest_care_plan(patient_id)
        if patient_id
        else session.get("guest_care_plan")
    )

    if vitals is None and isinstance(ctx.get("vitals"), dict):
        # Use session vitals only when explicitly complete; otherwise let ML run if full vitals provided
        vitals = payload.get("vitals")

    if medicines is None and ctx.get("scanned_medicines"):
        medicines = ctx.get("scanned_medicines")

    result = clinical_orchestrator.consult(
        message=message or "Comprehensive clinical risk & medication consultation",
        vitals=vitals,
        medicines=medicines,
        city=city,
        session_state=ctx,
        patient_profile=patient_obj,
        trend_alerts=trend_alerts,
        care_plan=care_plan,
        language=language,
    )

    review_id = None
    if result.get("needs_physician_review"):
        predicted_disease = result.get("prediction") or ctx["latest_ml"].get("label") or "Uncertain"
        confidence_score = float(result.get("probability") or (float(ctx["latest_ml"].get("score", 50)) / 100.0))
        session_ref = f"AGENT-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        review_id = insert_clinical_review(
            patient_id=patient_id,
            session_ref=session_ref,
            predicted_disease=predicted_disease,
            confidence_score=confidence_score,
            flag_reason=result.get("flag_reason") or "Agent clinical confidence review",
            sbar_dict=result.get("sbar"),
        )
        session["needs_physician_review"] = True
        session["flag_reason"] = result.get("flag_reason")
        session["latest_review_id"] = review_id
    else:
        session["needs_physician_review"] = False
        session["flag_reason"] = None

    result["review_id"] = review_id

    if result.get("recommended_specialist"):
        session["recommended_specialist"] = result["recommended_specialist"]

    actor_type = session.get("usertype", "guest")
    actor_id = session.get("patient_id") or session.get("username") or "guest"
    log_audit_event(
        actor_type,
        str(actor_id),
        "AGENT_CONSULT",
        target_id=str(review_id or "autonomous_consult"),
        ip_address=request.remote_addr,
    )
    return jsonify(result), 200


@app.route("/api/care_plan/generate", methods=["POST"])
def api_generate_care_plan():
    payload = request.get_json(silent=True) or {}
    language = str(payload.get("language", "en")).strip().lower()
    ctx = _get_workspace_context()

    disease = str(payload.get("disease") or ctx["latest_ml"].get("label") or "Healthy").strip()
    vitals = payload.get("vitals") or ctx.get("vitals") or {}
    shap_drivers = payload.get("key_risk_drivers") or ctx.get("key_risk_drivers") or []

    plan = generate_seven_day_care_plan(
        disease=disease,
        vitals=vitals,
        shap_drivers=shap_drivers,
        language=language,
    )

    patient_id = session.get("patient_id") if session.get("usertype") == "patient" else None
    if patient_id:
        saved = save_care_plan(patient_id, disease, plan)
        return jsonify({
            "plan_id": saved["id"],
            "condition_focus": saved["condition_focus"],
            "days": plan["days"],
            "completed_days": saved["completed_days"],
            "source": plan.get("source", "clinical_guidelines_fallback"),
            "saved": True,
        }), 200

    # Guest mode: keep a compact copy in session
    session["guest_care_plan"] = {
        "condition_focus": disease,
        "days": plan["days"],
        "completed_days": [],
    }
    return jsonify({
        "plan_id": None,
        "condition_focus": disease,
        "days": plan["days"],
        "completed_days": [],
        "source": plan.get("source", "clinical_guidelines_fallback"),
        "saved": False,
    }), 200


@app.route("/api/care_plan/toggle_day", methods=["POST"])
def api_toggle_care_plan_day():
    payload = request.get_json(silent=True) or {}
    plan_id = payload.get("plan_id")
    try:
        day = int(payload.get("day", 0))
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid day number."}), 400

    if day < 1 or day > 7:
        return jsonify({"error": "Day must be between 1 and 7."}), 400

    if plan_id is not None:
        updated = toggle_care_plan_day(int(plan_id), day)
        if updated is None:
            return jsonify({"error": "Care plan not found."}), 404
        return jsonify({
            "status": "ok",
            "plan_id": int(plan_id),
            "completed_days": updated,
            "progress_pct": round((len(updated) / 7.0) * 100),
        }), 200

    guest_plan = session.get("guest_care_plan")
    if not guest_plan:
        return jsonify({"error": "No active care plan in session."}), 404

    completed = set(int(d) for d in guest_plan.get("completed_days", []) if 1 <= int(d) <= 7)
    if day in completed:
        completed.remove(day)
    else:
        completed.add(day)
    updated_list = sorted(completed)
    guest_plan["completed_days"] = updated_list
    session["guest_care_plan"] = guest_plan
    return jsonify({
        "status": "ok",
        "plan_id": None,
        "completed_days": updated_list,
        "progress_pct": round((len(updated_list) / 7.0) * 100),
    }), 200


def _render_doctor_brief():
    ctx = _get_workspace_context()
    guidelines = load_guidelines()
    patient_obj = ctx.get("patient")
    patient_id = patient_obj.get("Patient ID") if patient_obj else None

    trend_alerts = analyze_patient_trends(patient_id) if patient_id else None
    care_plan = (
        get_latest_care_plan(patient_id)
        if patient_id
        else session.get("guest_care_plan")
    )

    language = str(request.args.get("language", "en")).strip().lower()
    sbar = build_sbar_doctor_brief(
        ctx,
        patient_profile=patient_obj,
        trend_alerts=trend_alerts,
        care_plan=care_plan,
        language=language,
    )

    now_dt = datetime.now()
    ref_prefix = f"PID-{patient_id}" if patient_id else "GUEST"
    reference_id = f"MEDI-{ref_prefix}-{now_dt.strftime('%Y%m%d-%H%M')}"

    actor_type = session.get("usertype", "guest")
    actor_id = session.get("patient_id") or session.get("username") or "guest"
    log_audit_event(
        actor_type,
        str(actor_id),
        "GENERATE_DOCTOR_BRIEF",
        target_id=reference_id,
        ip_address=request.remote_addr,
    )

    assistant_notes = [m for m in ctx["chat_history"] if m.get("role") == "assistant"]
    return render_template(
        "report.html",
        sbar=sbar,
        reference_id=reference_id,
        generated_at=now_dt.strftime("%Y-%m-%d %H:%M"),
        assistant_notes=assistant_notes,
        disclaimer=guidelines.get("standard_disclaimer", ""),
        **ctx,
    )


@app.route("/generate_report")
def generate_report():
    return _render_doctor_brief()


@app.route("/doctor_brief")
def doctor_brief():
    return _render_doctor_brief()


@app.route("/api/export/fhir/<patient_id>")
def api_export_fhir(patient_id):
    pid_clean = str(patient_id or "").strip()
    is_guest_export = pid_clean.lower() == "guest"

    if not is_guest_export:
        if not session.get("logged_in"):
            return jsonify({"error": "Authentication required to export patient FHIR record."}), 403
        usertype = session.get("usertype")
        if usertype != "admin" and str(session.get("patient_id") or "") != pid_clean:
            return jsonify({"error": "Unauthorized to export another patient's FHIR record."}), 403

        patient_obj = get_patient_by_id(pid_clean)
        if patient_obj is None:
            return jsonify({"error": "Patient record not found."}), 404
        predictions = get_patient_history(pid_clean)
        vitals_override = session.get("latest_vitals") if str(session.get("patient_id") or "") == pid_clean else None
        scanned_meds = session.get("scanned_medicines", []) if str(session.get("patient_id") or "") == pid_clean else []
    else:
        ctx = _get_workspace_context()
        patient_obj = ctx.get("patient") or {
            "Patient ID": "guest",
            "Name": "Guest Session Patient",
            "Gender": "unknown",
        }
        latest_ml = ctx.get("latest_ml") or {}
        predictions = [
            {
                "Disease": latest_ml.get("label", "Healthy"),
                "Risk Score": latest_ml.get("score", 92.0),
                "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Inputs": json.dumps(ctx.get("vitals") or {}),
            }
        ]
        vitals_override = ctx.get("vitals")
        scanned_meds = ctx.get("scanned_medicines", [])

    bundle = build_fhir_r4_bundle(
        patient_obj,
        predictions,
        scanned_meds=scanned_meds,
        vitals_override=vitals_override,
    )

    actor_type = session.get("usertype", "guest")
    actor_id = session.get("patient_id") or session.get("username") or "guest"
    log_audit_event(
        actor_type,
        str(actor_id),
        "EXPORT_FHIR_BUNDLE",
        target_id=pid_clean,
        ip_address=request.remote_addr,
    )

    safe_pid = re.sub(r"[^A-Za-z0-9_-]", "_", pid_clean) or "guest"
    return Response(
        json.dumps(bundle, indent=2),
        status=200,
        mimetype="application/fhir+json",
        headers={
            "Content-Disposition": f'attachment; filename="mediai_fhir_bundle_{safe_pid}.json"'
        },
    )


@app.route("/health")
def health_check():
    return jsonify({"status": "ok", "model_loaded": unified_model is not None})


@app.route("/login", methods=["GET", "POST"])
@limiter.limit("10 per minute", methods=["POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        usertype = request.form.get("usertype", "admin")

        if usertype == "patient":
            patient = login_patient(username, password)
            if patient:
                session["logged_in"] = True
                session["usertype"] = "patient"
                session["username"] = patient["Name"]
                session["patient_id"] = patient["Patient ID"]
                log_audit_event(
                    "patient",
                    patient["Patient ID"],
                    "LOGIN_SUCCESS",
                    target_id=patient["Patient ID"],
                    ip_address=request.remote_addr,
                )
                flash(f'Welcome back, {patient["Name"]}!', "success")
                return redirect(url_for("patient_dashboard"))
            else:
                log_audit_event(
                    "patient",
                    username,
                    "LOGIN_FAILED",
                    ip_address=request.remote_addr,
                )
                flash("Invalid Patient ID or Contact Number.", "danger")
        else:
            name = login_user(username, password)
            if name:
                session["logged_in"] = True
                session["usertype"] = "admin"
                session["username"] = name
                log_audit_event(
                    "admin",
                    username,
                    "LOGIN_SUCCESS",
                    target_id=username,
                    ip_address=request.remote_addr,
                )
                flash("Admin Login successful!", "success")
                return redirect(url_for("dashboard"))
            else:
                log_audit_event(
                    "admin",
                    username,
                    "LOGIN_FAILED",
                    ip_address=request.remote_addr,
                )
                flash("Invalid Admin credentials.", "danger")

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        import random

        patients = get_patients()
        existing_ids = patients["Patient ID"].astype(str).values if not patients.empty else []

        while True:
            new_id = str(random.randint(1200, 1900))
            if new_id not in existing_ids:
                break

        patient_data = {
            "Patient ID": new_id,
            "Name": request.form["name"],
            "Age": request.form["age"],
            "Gender": request.form["gender"],
            "Blood Group": request.form.get("blood_group", ""),
            "Contact": request.form.get("contact", ""),
            "City/Village": request.form.get("city_village", ""),
            "Medical History": "",
        }

        add_patient_data(patient_data)
        log_audit_event(
            "patient",
            new_id,
            "PATIENT_REGISTERED",
            target_id=new_id,
            ip_address=request.remote_addr,
        )
        flash(
            f"Account created successfully! Your Patient ID is {new_id}. Please login with this ID and your Contact Number.",
            "success",
        )
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/patient_dashboard")
def patient_dashboard():
    if not session.get("logged_in") or session.get("usertype") != "patient":
        return redirect(url_for("login"))

    patient_id = session.get("patient_id")
    patient = get_patient_by_id(patient_id)
    history = get_patient_history(patient_id)

    if patient is None:
        session.clear()
        flash("Session expired or invalid. Please login again.", "warning")
        return redirect(url_for("login"))

    trend_analysis = analyze_patient_trends(patient_id)
    care_plan = get_latest_care_plan(patient_id)

    return render_template(
        "patient_dashboard.html",
        patient=patient,
        history=history,
        trend_analysis=trend_analysis,
        care_plan=care_plan,
    )


@app.route("/patient_records/<patient_id>")
def view_patient_records(patient_id):
    if not session.get("logged_in") or session.get("usertype") != "admin":
        log_audit_event(
            session.get("usertype", "anonymous"),
            str(session.get("username") or "unknown"),
            "UNAUTHORIZED_RECORD_ACCESS",
            target_id=patient_id,
            ip_address=request.remote_addr,
        )
        flash("Unauthorized access.", "danger")
        return redirect(url_for("login"))

    log_audit_event(
        "admin",
        str(session.get("username") or "admin"),
        "VIEW_PATIENT_RECORD",
        target_id=patient_id,
        ip_address=request.remote_addr,
    )
    patient = get_patient_by_id(patient_id)
    history = get_patient_history(patient_id)

    if patient is None:
        flash("Patient not found.", "danger")
        return redirect(url_for("dashboard"))

    trend_analysis = analyze_patient_trends(patient_id)
    care_plan = get_latest_care_plan(patient_id)

    return render_template(
        "patient_dashboard.html",
        patient=patient,
        history=history,
        trend_analysis=trend_analysis,
        care_plan=care_plan,
        view_only=True,
    )


@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))


@app.route("/dashboard")
def dashboard():
    if not session.get("logged_in"):
        flash("Please login to access the dashboard.", "warning")
        return redirect(url_for("login"))

    if session.get("usertype") == "patient":
        return redirect(url_for("patient_dashboard"))

    patients_df = get_patients()
    patients = patients_df.to_dict("records")

    total = len(patients)
    male = len([p for p in patients if p.get("Gender") == "Male"])
    female = len([p for p in patients if p.get("Gender") == "Female"])
    clinical_reviews = fetch_clinical_reviews(limit=30)

    return render_template(
        "dashboard.html",
        patients=patients,
        total_patients=total,
        male_patients=male,
        female_patients=female,
        clinical_reviews=clinical_reviews,
    )


@app.route("/review_queue")
def review_queue():
    if not session.get("logged_in") or session.get("usertype") != "admin":
        if request.accept_mimetypes.best == "application/json":
            return jsonify({"error": "Admin authorization required."}), 403
        flash("Admin access required for physician verification queue.", "warning")
        return redirect(url_for("login"))

    status_filter = request.args.get("status")
    reviews = fetch_clinical_reviews(status=status_filter, limit=50)
    return jsonify({"reviews": reviews, "count": len(reviews)}), 200


@app.route("/api/review_queue/<int:review_id>/resolve", methods=["POST"])
def api_resolve_review_queue(review_id):
    if not session.get("logged_in") or session.get("usertype") != "admin":
        return jsonify({"error": "Admin authorization required."}), 403

    payload = request.get_json(silent=True) or {}
    status = str(payload.get("status", "APPROVED")).strip().upper()
    if status not in {"APPROVED", "OVERRIDDEN", "PENDING_REVIEW"}:
        return jsonify({"error": "Invalid review status."}), 400

    reviewer_notes = str(payload.get("reviewer_notes", "")).strip() or None
    override_disease = str(payload.get("override_disease", "")).strip() or None

    updated = resolve_clinical_review(
        review_id,
        status=status,
        reviewer_notes=reviewer_notes,
        override_disease=override_disease,
    )
    if updated is None:
        return jsonify({"error": "Clinical review item not found."}), 404

    log_audit_event(
        "admin",
        str(session.get("username") or "admin"),
        "RESOLVE_CLINICAL_REVIEW",
        target_id=f"{review_id}:{status}",
        ip_address=request.remote_addr,
    )
    return jsonify({"status": "ok", "review": updated}), 200


@app.route("/predict")
def predict_page():
    patient_id = request.args.get("patient_id", session.get("patient_id"))
    patient = None
    if patient_id:
        p_data = get_patient_by_id(patient_id)
        if p_data is not None:
            patient = p_data

    return render_template("predict.html", patient=patient)


@app.route("/result", methods=["POST"])
def predict_result():
    if unified_model is None:
        flash("Unified Model not loaded. Please train models.", "danger")
        return redirect(url_for("home"))

    try:
        result = _run_unified_prediction(request.form)
        return render_template(
            "result.html",
            prediction=result["prediction"],
            probability=result["probability"],
            recommended_specialist=result["recommended_specialist"],
            class_probabilities=result["class_probabilities"],
            key_risk_drivers=result["key_risk_drivers"],
            traffic_light=result["traffic_light"],
            summary_text=result["summary_text"],
            needs_physician_review=result["needs_physician_review"],
            flag_reason=result["flag_reason"],
            review_id=result["review_id"],
            disease="Unified Analysis",
        )
    except Exception as e:
        flash(f"Error processing prediction: {str(e)}", "danger")
        return redirect(url_for("predict_page"))


@app.route("/find_doctor", methods=["GET", "POST"])
def find_doctor():
    cities, specializations = get_doctor_search_options()

    selected_city = ""
    selected_spec = ""
    doctors = []
    searched = False
    spec_notice = None

    if request.method == "POST":
        searched = True
        selected_city = request.form.get("city", "")
        selected_spec = request.form.get("specialization", "")
    else:
        requested_spec = request.args.get("specialization") or session.get("recommended_specialist", "")
        if requested_spec:
            if requested_spec in specializations:
                selected_spec = requested_spec
                searched = True
            elif requested_spec in SPECIALIST_ALIASES:
                mapped = SPECIALIST_ALIASES[requested_spec]
                selected_spec = mapped if mapped in specializations else ""
                searched = bool(selected_spec)
                spec_notice = (
                    f"AI recommended {requested_spec}; showing matching {mapped} "
                    f"specialists available in the clinic directory."
                )

    total_doctors = 0
    if searched:
        doctors = search_doctors(selected_city, selected_spec)
        doctors.sort(
            key=lambda d: (float(d.get("Rating", 0) or 0), int(d.get("Doctor Experience (Years)", 0) or 0)),
            reverse=True,
        )
        total_doctors = len(doctors)
        doctors = doctors[:36]

    return render_template(
        "find_doctor.html",
        cities=cities,
        specializations=specializations,
        doctors=doctors,
        total_doctors=total_doctors,
        searched=searched,
        selected_city=selected_city,
        selected_spec=selected_spec,
        spec_notice=spec_notice,
        appointments=session.get("appointments", []),
    )


@app.route("/api/book_appointment", methods=["POST"])
def api_book_appointment():
    data = request.get_json(silent=True) or {}
    doctor_name = str(data.get("doctor_name", "")).strip()
    specialization = str(data.get("specialization", "")).strip()
    hospital = str(data.get("hospital", "")).strip()
    location = str(data.get("location", "")).strip()
    slot_date = str(data.get("slot_date", "")).strip()
    slot_time = str(data.get("slot_time", "")).strip()
    notes = str(data.get("notes", "")).strip()

    if not doctor_name or not slot_date or not slot_time:
        return jsonify({"error": "Doctor, date, and time slot are required."}), 400

    booking = {
        "reference": f"MED-{datetime.now().strftime('%H%M%S')}",
        "doctor_name": doctor_name,
        "specialization": specialization,
        "hospital": hospital,
        "location": location,
        "slot_date": slot_date,
        "slot_time": slot_time,
        "notes": notes[:160],
        "booked_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }

    appointments = list(session.get("appointments", []))
    appointments.append(booking)
    session["appointments"] = appointments[-3:]

    return jsonify({"status": "confirmed", "booking": booking})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
