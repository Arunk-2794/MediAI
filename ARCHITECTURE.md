# MediAI Architecture & Developer Reference

## 1. Repository Structure

```text
project/
├── app.py                             # Flask application, startup init, web routes & JSON REST APIs
├── llm_assistant.py                   # RAG guideline retrieval, Gemini structured JSON call & fallback
├── utils.py                           # Compatibility facade over database/db.py + doctor CSV search
├── train_models.py                    # 13-feature Random Forest trainer & artifact serializer
├── generate_comprehensive_data.py     # Synthetic 8-class clinical dataset generator
├── run_app.ps1                        # PowerShell setup and local server launcher
├── Procfile                           # Gunicorn production entrypoint (--workers 2 --threads 4 --preload)
├── requirements.txt                   # Python dependencies
├── .env.example                       # Environment variable template (SECRET_KEY, GEMINI_API_KEY)
├── database/
│   ├── __init__.py
│   ├── schema.sql                     # SQLite DDL (users, patients, predictions, index, FK cascade)
│   ├── db.py                          # Connection manager, idempotent CSV->SQLite migration, parameterized queries
│   └── mediai.db                      # Runtime SQLite database (gitignored, auto-created by init_db)
├── data/
│   ├── medical_guidelines.json        # Read-only curated clinical clusters, red flags & specialist mappings
│   ├── users.csv                      # Legacy seed CSV (imported idempotently on first DB startup)
│   ├── patients.csv                   # Legacy seed CSV (imported idempotently on first DB startup)
│   └── history.csv                    # Legacy seed CSV (imported idempotently on first DB startup)
├── datasets/
│   ├── disease_dataset.csv            # 13-feature training dataset (8 clinical target labels)
│   └── doctor_dataset.csv             # 2,000-record specialist directory (read-only)
├── models/
│   ├── unified_model.pkl              # Trained RandomForestClassifier (13 features, 8 classes)
│   ├── unified_scaler.pkl             # Fitted StandardScaler with feature_names_in_
│   └── unified_encoders.pkl           # Dict of 6 fitted LabelEncoders
├── static/
│   ├── css/mediai.css                 # Clinical design system, 3-column workspace, responsive utilities
│   ├── js/assistant.js                # Chat composer, SVG diagnostic node updates, modals & telemetry
│   └── images/
└── templates/
    ├── base.html                      # Master layout (top navbar, mobile drawer, flash alerts, footer)
    ├── index.html                     # Opening 3-column Smart Assistant workspace (/)
    ├── find_doctor.html               # Specialist directory, rating sort, quick filter & booking modal
    ├── predict.html                   # 13-feature clinical risk form with presets & BMI helper
    ├── result.html                    # ML prediction result + Chart.js 8-class probability breakdown
    ├── report.html                    # Printable clinical summary dossier (/generate_report)
    ├── patient_dashboard.html         # Patient profile, Chart.js risk trend & screening history
    ├── dashboard.html                 # Admin patient directory & search filter
    ├── login.html                     # Admin & Patient authentication portal
    └── register.html                  # New patient registration form
```

---

## 2. Core Data Flows

### A. Startup Initialization (`app.py`)
1. `load_dotenv()` loads `.env` variables (`SECRET_KEY`, `GEMINI_API_KEY`, `GEMINI_MODEL`).
2. `load_models()` resolves `models/unified_*.pkl` via `BASE_DIR` and loads the classifier, scaler, and encoders into memory once at startup (shared across Gunicorn workers via `--preload`).
3. `database.db.init_db()` ensures `database/mediai.db` exists using `database/schema.sql`, enforces `PRAGMA foreign_keys = ON`, and idempotently migrates legacy rows from `data/users.csv`, `data/patients.csv`, and `data/history.csv` (hashing admin passwords with `werkzeug.security.generate_password_hash`).

### B. Opening Workspace & LLM + RAG Triage (`/` and `/api/chat`)
1. `GET /` renders `templates/index.html` immediately in Guest Demo mode (or auto-loads patient profile, latest vitals, and screening score when `session['patient_id']` is set).
2. `POST /api/chat` sends the user prompt to `llm_assistant.analyze_symptoms()`:
   - **Retrieval:** `retrieve_clinical_context()` scores token/phrase matches against `data/medical_guidelines.json`, detects emergency red flags, and extracts deduplicated symptom tags.
   - **LLM Call & Validation:** If `GEMINI_API_KEY` is configured, `_call_gemini_structured()` requests strict JSON from `google-genai` and validates all required keys/types via `validate_response_schema()`.
   - **Resilient Fallback:** If `GEMINI_API_KEY` is absent, rate-limited, or returns invalid output, `_build_fallback_response()` constructs a guideline-grounded structured response.
   - **Dynamic Telemetry:** Computes node weights (`Symptom Pattern -> Clinical Context -> Risk Assessment`) for the right-column SVG network and updates compact Flask cookie session state (`_compact_history_for_session`).

### C. 13-Feature ML Risk Prediction (`/api/predict`, `/predict`, `/result`)
1. Inputs (`Age`, `Gender`, `BMI`, `BloodPressure_Systolic`, `BloodPressure_Diastolic`, `Glucose_Fasting_mg_dL`, `Cholesterol_Total_mg_dL`, `Smoking`, `AlcoholIntake`, `PhysicalActivity`, `DietQuality`, `SleepHours`, `FamilyHistory`) are processed in `_run_unified_prediction()`.
2. `_resolve_family_history()` maps the UI `"Multiple"` option to a clinically aligned trained label (`Diabetes`, `Hypertension`, or `HeartDisease`) before `_safe_transform()` encodes the 6 categorical features.
3. A `pandas.DataFrame` with exact training column names is scaled via `unified_scaler.transform()` and scored via `unified_model.predict()` and `unified_model.predict_proba()`.
4. Authenticated patients have results persisted to the SQLite `predictions` table (`save_prediction` -> `insert_prediction`).

### D. Specialist Matching & Reporting (`/find_doctor`, `/api/book_appointment`, `/generate_report`)
- `/find_doctor` accepts `?specialization=...` or `session['recommended_specialist']`, maps specialty aliases (`Endocrinologist` / `Pulmonologist` -> `General Physician` in `doctor_dataset.csv`) with a clear UI notice, sorts matches by rating and experience, and renders the top 36 cards.
- `POST /api/book_appointment` stores demo consultation requests in `session['appointments']`.
- `GET /generate_report` compiles patient/guest info, vitals, extracted symptoms, AI triage notes, ML risk scores, and scheduled consultations into a print-ready view (`templates/report.html`).

---

## 3. Coding Rules for Future Edits

1. **Path Resolution:** Always resolve file paths relative to `BASE_DIR = os.path.dirname(os.path.abspath(__file__))`—never assume the process working directory.
2. **Database Safety:** Keep `PRAGMA foreign_keys = ON;` enabled on every SQLite connection in `database/db.py`, and use parameterized (`?`) SQL statements exclusively. Never store plaintext passwords.
3. **CSV Dataset Preservation:** When reading `datasets/disease_dataset.csv` for training, always pass `keep_default_na=False` so literal `"None"` strings in `AlcoholIntake` and `FamilyHistory` are never converted to `NaN`.
4. **Template Inheritance:** All pages extend `templates/base.html`. Keep the 3-column workspace (`index.html`) and print view (`report.html`) inside `{% block main %}`, and standard subpages inside `{% block content %}`.
5. **Session Size Discipline:** Keep Flask cookie `session` compact (cap stored chat history and appointment entries) so cookies never exceed browser 4 KB limits.
6. **LLM Safety & Guardrails:** Never bypass `validate_response_schema()` or drop the medical disclaimer and red-flag escalation floor in `llm_assistant.py`.
