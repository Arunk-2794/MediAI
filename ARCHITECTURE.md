# MediAI v2.0 Architecture & Developer Reference

## 1. Repository Structure

```text
project/
├── app.py                             # Flask app, rate limiter, security headers, web routes & JSON REST APIs
├── llm_assistant.py                   # RAG guideline retrieval, Gemini chat + Vision OCR & schema validation
├── utils.py                           # Compatibility facade over database/db.py + doctor CSV search
├── train_models.py                    # 13-feature Random Forest trainer (keep_default_na=False) & serializer
├── generate_comprehensive_data.py     # Synthetic 8-class clinical dataset generator
├── run_app.ps1                        # PowerShell setup and local server launcher
├── render.yaml                        # Render Blueprint (Python web service + Gunicorn + health check)
├── Procfile                           # Gunicorn production entrypoint (--workers 2 --threads 4 --preload)
├── requirements.txt                   # Python dependencies (including shap, cryptography, Flask-Limiter, pytest)
├── .env.example                       # Env var template (SECRET_KEY, MEDIAI_ENCRYPTION_KEY, GEMINI_API_KEY)
├── database/
│   ├── __init__.py
│   ├── crypto.py                      # Fernet field-level PII encryption/decryption (MEDIAI_ENCRYPTION_KEY)
│   ├── schema.sql                     # SQLite DDL (users, patients, predictions, audit_logs, indexes)
│   ├── db.py                          # Connection manager (MEDIAI_DB_PATH), CSV->SQLite migration, audit logging
│   └── mediai.db                      # Runtime SQLite database (gitignored, auto-created by init_db)
├── ml/
│   ├── __init__.py
│   └── explainer.py                   # Persistent SHAP TreeExplainer computing top 4 Key Risk Drivers
├── data/
│   ├── medical_guidelines.json        # Read-only curated clinical clusters, red flags & specialist mappings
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
│   ├── css/mediai.css                 # Clinical design system, 3-column workspace, XAI & upload styles
│   ├── js/assistant.js                # Chat composer, SVG diagnostic network, SHAP & Lab OCR upload logic
│   └── images/
├── templates/
│   ├── base.html                      # Master layout (top navbar, mobile drawer, flash alerts, footer)
│   ├── index.html                     # Opening 3-column Smart Assistant workspace (/)
│   ├── find_doctor.html               # Specialist directory, rating sort, quick filter & booking modal
│   ├── predict.html                   # 13-feature form with Lab Report Vision dropzone, presets & BMI helper
│   ├── result.html                    # ML prediction result, Chart.js probabilities & SHAP Key Risk Drivers
│   ├── report.html                    # Printable clinical summary dossier (/generate_report)
│   ├── patient_dashboard.html         # Patient profile, Chart.js risk trend & screening history
│   ├── dashboard.html                 # Admin patient directory & search filter
│   ├── login.html                     # Admin & Patient authentication portal
│   └── register.html                  # New patient registration form
└── tests/
    └── test_mediai.py                 # Automated pytest suite using isolated temp SQLite DB
```

---

## 2. Core Data Flows (MediAI v2.0)

### A. Startup Initialization (`app.py`)
1. `load_dotenv()` loads `.env` variables (`SECRET_KEY`/`FLASK_SECRET_KEY`, `MEDIAI_ENCRYPTION_KEY`, `GEMINI_API_KEY`, `MEDIAI_DB_PATH`).
2. `database.db.init_db()` resolves the active database via `MEDIAI_DB_PATH` (defaulting to `database/mediai.db`), applies `database/schema.sql`, enforces `PRAGMA foreign_keys = ON`, idempotently migrates legacy CSV rows, and encrypts any legacy plaintext `patients` PII rows.
3. `load_models()` loads `models/unified_*.pkl` once at startup and calls `ml.explainer.init_explainer(unified_model)` to pre-initialize `shap.TreeExplainer`.
4. `Flask-Limiter` (`memory://`) attaches per-IP limits to `/api/chat` (`20/min`), `/api/analyze_report` (`10/min`), `/api/predict` (`30/min`), and `/login` (`10/min` POST), while `@app.after_request` sets security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).

### B. Multimodal Lab Report Vision OCR (`POST /api/analyze_report`)
1. Validates extension (`png`, `jpg`, `jpeg`, `webp`, `pdf`) and enforces a 5 MB in-memory cap (`MAX_REPORT_BYTES`) without writing sensitive files to disk.
2. Logs an immutable `ANALYZE_LAB_REPORT` event in `audit_logs`.
3. `llm_assistant.extract_vitals_from_report()` sends the document bytes to Gemini Vision requesting strict JSON (`extracted_vitals` for the 13 form fields + `abnormal_markers`), validating and normalizing output before returning it to the UI auto-fill handler.

### C. 13-Feature ML Risk Prediction & SHAP XAI (`/api/predict`, `/predict`, `/result`)
1. `_resolve_family_history()` maps UI `"Multiple"` to a clinically aligned trained label before `_safe_transform()` encodes all 6 categorical features.
2. `unified_scaler.transform()` and `unified_model.predict_proba()` produce the predicted class and 8-class probability distribution.
3. `ml.explainer.explain_prediction()` computes SHAP values for the predicted class via `TreeExplainer` and returns the top 4 `key_risk_drivers` (`feature`, `label`, `value`, `impact`, `direction`), rendered on `/result` and in the `/` Diagnostic Insights panel.

### D. HIPAA-Inspired PII Encryption & Audit Logging (`database/`)
- `database/crypto.py` uses `cryptography.fernet.Fernet` (`MEDIAI_ENCRYPTION_KEY`, with a logged local dev fallback) to encrypt `patients.contact` and `patients.medical_history` at rest and decrypt transparently on read.
- `audit_logs` records `LOGIN_SUCCESS`, `LOGIN_FAILED`, `PATIENT_REGISTERED`, `VIEW_PATIENT_RECORD`, `UNAUTHORIZED_RECORD_ACCESS`, and `ANALYZE_LAB_REPORT` events with actor identity, target ID, and client IP.

---

## 3. Coding Rules for Future Edits

1. **Path Resolution:** Always resolve file paths relative to `BASE_DIR` or `MEDIAI_DB_PATH`—never assume the process working directory.
2. **Database Safety:** Keep `PRAGMA foreign_keys = ON;` enabled on every SQLite connection in `database/db.py`, use parameterized (`?`) SQL statements exclusively, and encrypt `contact` / `medical_history` via `encrypt_pii()`.
3. **CSV Dataset Preservation:** When reading `datasets/disease_dataset.csv` for training, always pass `keep_default_na=False` so literal `"None"` strings are never converted to `NaN`.
4. **In-Memory Sensitive Uploads:** Never persist uploaded lab reports (`POST /api/analyze_report`) to disk.
5. **Test Isolation:** Run `pytest` using `MEDIAI_DB_PATH` pointed at a temporary path so `database/mediai.db` is never mutated by tests.
