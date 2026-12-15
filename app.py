from datetime import datetime
import os
import re

from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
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
    analyze_symptoms,
    extract_vitals_from_report,
    get_specialist_for_disease,
    load_guidelines,
)
from ml.explainer import explain_prediction, init_explainer
from utils import (
    add_patient as add_patient_data,
    get_doctor_search_options,
    get_patient_by_id,
    get_patient_history,
    get_patients,
    login_patient,
    login_user,
    save_prediction,
    search_doctors,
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
        init_explainer(unified_model)
        print("Unified Model Loaded Successfully.")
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


def _run_unified_prediction(data):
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
        features_scaled, raw_values, feature_cols, classes, prediction, top_k=4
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

    return {
        "prediction": prediction,
        "probability": max_prob,
        "risk_score": risk_score,
        "class_probabilities": class_probs,
        "recommended_specialist": recommended_specialist,
        "diagnostic_insights": diagnostic_insights,
        "key_risk_drivers": key_risk_drivers,
    }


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
    if not message:
        return jsonify({"error": "Please enter a symptom description or question."}), 400

    ctx = _get_workspace_context()
    patient_context = {
        "vitals": ctx["vitals"],
        "latest_prediction": ctx["latest_ml"].get("label"),
        "risk_score": ctx["latest_ml"].get("score"),
    }

    result = analyze_symptoms(message, patient_context=patient_context)
    now_str = datetime.now().strftime("%I:%M %p")
    result["timestamp"] = now_str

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


@app.route("/api/analyze_report", methods=["POST"])
@limiter.limit("10 per minute")
def api_analyze_report():
    if "report_file" not in request.files:
        return jsonify({"error": "No report_file field found in upload."}), 400

    report_file = request.files["report_file"]
    filename = (report_file.filename or "").strip()
    if not filename or "." not in filename:
        return jsonify({"error": "Please select a valid PNG, JPG, WEBP, or PDF lab report."}), 400

    ext = filename.rsplit(".", 1)[-1].lower()
    if ext not in ALLOWED_REPORT_MIMES:
        return jsonify({"error": f"Unsupported file type '.{ext}'. Allowed: PNG, JPG, JPEG, WEBP, PDF."}), 400

    # Read strictly in memory (up to 5 MB + 1 byte) without writing sensitive files to disk
    file_bytes = report_file.read(MAX_REPORT_BYTES + 1)
    if not file_bytes:
        return jsonify({"error": "Uploaded file is empty."}), 400
    if len(file_bytes) > MAX_REPORT_BYTES:
        return jsonify({"error": "File exceeds the 5 MB size limit."}), 413

    actor_type = session.get("usertype", "guest")
    actor_id = session.get("patient_id") or session.get("username") or "guest"
    log_audit_event(
        actor_type,
        str(actor_id),
        "ANALYZE_LAB_REPORT",
        target_id=filename,
        ip_address=request.remote_addr,
    )

    mime_type = ALLOWED_REPORT_MIMES[ext]
    result = extract_vitals_from_report(file_bytes, mime_type)

    if "error" in result:
        status_code = int(result.pop("status_code", 422))
        return jsonify(result), status_code

    return jsonify(result), 200


@app.route("/generate_report")
def generate_report():
    ctx = _get_workspace_context()
    guidelines = load_guidelines()
    assistant_notes = [m for m in ctx["chat_history"] if m.get("role") == "assistant"]
    return render_template(
        "report.html",
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"),
        assistant_notes=assistant_notes,
        disclaimer=guidelines.get("standard_disclaimer", ""),
        **ctx,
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

    return render_template("patient_dashboard.html", patient=patient, history=history)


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

    return render_template("patient_dashboard.html", patient=patient, history=history, view_only=True)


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

    return render_template(
        "dashboard.html",
        patients=patients,
        total_patients=total,
        male_patients=male,
        female_patients=female,
    )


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
