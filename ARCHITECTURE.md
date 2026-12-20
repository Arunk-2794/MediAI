# MediAI v4.0 Architecture & Developer Reference

## 1. Repository Structure

```text
project/
├── app.py                             # Flask app, rate limiter, security headers, web routes & REST APIs
├── llm_assistant.py                   # Red-flag detector, 3-turn triage, Vision OCR, Medicine Scanner, 7-day plan & SBAR
├── utils.py                           # Compatibility facade over database/db.py + doctor CSV search
├── train_models.py                    # 13-feature Random Forest trainer (keep_default_na=False) & serializer
├── generate_comprehensive_data.py     # Synthetic 8-class clinical dataset generator
├── run_app.ps1                        # PowerShell setup and local server launcher
├── render.yaml                        # Render Blueprint (Python web service + Gunicorn + health check)
├── Procfile                           # Gunicorn production entrypoint (--workers 2 --threads 4 --preload)
├── requirements.txt                   # Python dependencies
├── .env.example                       # Env var template (SECRET_KEY, MEDIAI_ENCRYPTION_KEY, GEMINI_API_KEY)
├── database/
│   ├── __init__.py
│   ├── crypto.py                      # Fernet field-level PII encryption/decryption (MEDIAI_ENCRYPTION_KEY)
│   ├── schema.sql                     # SQLite DDL (users, patients, predictions, audit_logs, care_plans, clinical_reviews)
│   ├── db.py                          # Connection manager (MEDIAI_DB_PATH), trends, care plans, reviews & audit logs
│   └── mediai.db                      # Runtime SQLite database (gitignored, auto-created by init_db)
├── ml/
│   ├── __init__.py
│   ├── clinical_agent.py              # ClinicalOrchestrator (4-tool agent loop) + evaluate_clinical_confidence HITL gate
│   ├── explainer.py                   # Persistent SHAP TreeExplainer with English & Telugu feature labels
│   └── fhir_exporter.py               # HL7 FHIR R4 Bundle exporter (Patient, LOINC Observations, Condition, Meds)
├── data/
│   ├── medical_guidelines.json        # Read-only clinical clusters, red flags & specialist mappings
│   ├── users.csv                      # Legacy seed CSV (migrated idempotently on startup)
│   ├── patients.csv                   # Legacy seed CSV (migrated idempotently on startup)
│   └── history.csv                    # Legacy seed CSV (migrated idempotently on startup)
├── datasets/
│   ├── disease_dataset.csv            # 13-feature training dataset (8 clinical target labels)
│   └── doctor_dataset.csv             # 2,000-record specialist directory (read-only)
├── models/
│   ├── unified_model.pkl              # Trained RandomForestClassifier (13 features, 8 classes)
│   ├── unified_scaler.pkl             # Fitted StandardScaler with feature_names_in_
│   └── unified_encoders.pkl           # Dict of 6 fitted LabelEncoders
├── static/
│   ├── css/mediai.css                 # Warm accessible healthcare design system, agent timeline, HITL pills & print SBAR
│   ├── js/assistant.js                # 3-turn triage UI, 108 banner, voice mic, scanners & Full AI Care Agent client
│   └── images/
├── templates/
│   ├── base.html                      # Master layout, English | తెలుగు i18n toggle, mobile drawer
│   ├── index.html                     # Simplified 4-card home screen, tap symptoms, voice mic & AI agent controls
│   ├── predict.html                   # 3-step guided health checkup wizard with auto-BMI & lab upload
│   ├── result.html                    # Traffic-light banner, HITL queue badge, agent steps, SHAP bars & 7-day plan
│   ├── report.html                    # Printable 1-page SBAR Doctor Visit Brief (/doctor_brief, /generate_report)
│   ├── patient_dashboard.html         # Health Trend Insights, Chart.js trend, 7-day checklist & history
│   ├── find_doctor.html               # Specialist directory, rating sort, quick filter & booking modal
│   ├── dashboard.html                 # Admin Physician Verification Queue (HITL) + patient directory
│   ├── login.html                     # Admin & Patient authentication portal
│   └── register.html                  # New patient registration form
└── tests/
    └── test_mediai.py                 # Automated pytest suite (12 tests) using isolated temp SQLite DB
```

---

## 2. Core Data Flows (MediAI v4.0)

### A. Startup & Security (`app.py`, `database/`)
- `init_db()` initializes `users`, `patients`, `predictions`, `audit_logs`, `care_plans`, and `clinical_reviews` in SQLite (`MEDIAI_DB_PATH` or `database/mediai.db`), enforces `PRAGMA foreign_keys = ON`, migrates CSV seeds idempotently, and encrypts legacy `patients` PII rows via Fernet (`database/crypto.py`).
- `load_models()` loads `models/unified_*.pkl` and initializes `shap.TreeExplainer` once at startup.
- `Flask-Limiter` enforces limits on `/api/chat` (`20/min`), `/api/agent/consult` (`15/min`), `/api/analyze_report` (`10/min`), `/api/scan_medicine` (`10/min`), `/api/voice_consult` (`10/min`), `/api/predict` (`30/min`), and `/login` (`10/min` POST), alongside `@app.after_request` security headers.

### G. Ambient Voice-to-SBAR & HL7 FHIR R4 Export (`POST /api/voice_consult`, `GET /api/export/fhir/<patient_id>`)
- Browser `MediaRecorder` captures up to 60s of Telugu/English audio (`audio/webm`, `audio/mp4`, `audio/mpeg`, `audio/wav`, `audio/ogg`, <= 10 MB in memory). `process_ambient_voice_consult()` extracts transcript, symptoms, spoken vitals, and medicines, triggers `detect_emergency_red_flags()`, merges into session SBAR, and logs `VOICE_CONSULT`.
- `build_fhir_r4_bundle()` packages `Patient`, LOINC-coded `Observation` vitals, ML `Condition`, and `MedicationStatement` entries into an `application/fhir+json` Bundle and logs `EXPORT_FHIR_BUNDLE`.

### F. Autonomous Clinical Agent & HITL Review Queue (`ml/clinical_agent.py`, `/api/agent/consult`, `/review_queue`)
- `ClinicalOrchestrator.consult()` runs Gemini function calling (`AutomaticFunctionCallingConfig(disable=True)`) or a deterministic 4-step pipeline when `GEMINI_API_KEY` is absent: `tool_run_ml_risk_assessment` -> `tool_check_medication_safety` -> `tool_match_specialist_doctor` -> `tool_draft_sbar_brief`.
- `evaluate_clinical_confidence()` flags any screening with probability `< 0.70` or critical vitals/symptoms conflicting with `"Healthy"` into `clinical_reviews` (`PENDING_REVIEW`) for clinician resolution on `/dashboard` (`POST /api/review_queue/<id>/resolve`, auditing `RESOLVE_CLINICAL_REVIEW`).

### B. Module 1 — Deterministic Red-Flag Detector & 3-Turn Doctor Triage (`/api/chat`)
- `detect_emergency_red_flags()` runs before any LLM call to catch cardiac/stroke/pulmonary emergencies, `BP >= 180/120`, and `glucose >= 300` or `< 55`, immediately returning `{"emergency": True, "urgency": "CRITICAL", "helpline": "108"}` in English or Telugu.
- `triage_stage` (`1` → `2` → `3`) and `triage_context` persist in Flask `session`: Turns 1–2 ask clarifying questions with quick-reply chips; Turn 3 synthesizes ranked causes, warning signs, home care, and specialist guidance.

### C. Module 2 — Prescription & Medicine Safety Scanner (`POST /api/scan_medicine`)
- Reads up to 5 MB in memory via `_read_validated_upload()`, calls `analyze_prescription_or_medicine()`, and cross-checks extracted salts against `patient_context` (`latest_ml`, `medical_history`, `vitals`) via `_check_local_medicine_interactions()`. Stores compact medicine context in `session` for SBAR handoff and logs `SCAN_MEDICINE` in `audit_logs`.

### D. Module 3 — Longitudinal Health Twin & 7-Day Care Plan (`/patient_dashboard`, `/api/care_plan/*`)
- `analyze_patient_trends(patient_id)` inspects the last 2–5 stored `predictions` to emit rising/improving alerts for Fasting Sugar, Systolic BP, BMI, and condition transitions.
- `generate_seven_day_care_plan()` builds a 7-day Indian/South Indian lifestyle & diet plan persisted in `care_plans` (`save_care_plan`, `toggle_care_plan_day`).

### E. Module 4 — One-Click SBAR Doctor Visit Brief (`GET /doctor_brief`, `GET /generate_report`)
- `build_sbar_doctor_brief()` consolidates session triage, patient demographics/history, scanned medicines, longitudinal trends, ML prediction, top 4 SHAP risk drivers, abnormal lab markers, care plan progress, and 3 tailored doctor questions into `templates/report.html` (`@media print` single-page PDF layout), logging `GENERATE_DOCTOR_BRIEF` in `audit_logs`.

---

## 3. Coding Rules for Future Edits

1. **Path Resolution:** Always resolve file paths relative to `BASE_DIR` or `MEDIAI_DB_PATH`—never assume the process working directory.
2. **Database Safety:** Keep `PRAGMA foreign_keys = ON;` enabled on every SQLite connection in `database/db.py`, use parameterized (`?`) SQL statements exclusively, and encrypt `contact` / `medical_history` via `encrypt_pii()`.
3. **CSV Dataset Preservation:** Always pass `keep_default_na=False` when reading `datasets/disease_dataset.csv` in `train_models.py`.
4. **In-Memory Sensitive Uploads:** Never persist uploaded lab reports (`/api/analyze_report`), medicine scans (`/api/scan_medicine`), or voice recordings (`/api/voice_consult`) to disk.
5. **Test Isolation:** Always run `pytest` with `MEDIAI_DB_PATH` pointed at a temporary path so `database/mediai.db` is never modified during tests.
