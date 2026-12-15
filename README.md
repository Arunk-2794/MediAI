# MediAI v2.0 — Clinical Smart Assistant, XAI & Multimodal Triage Platform

MediAI is a full-stack clinical decision-support web application combining a **3-column real-time AI workspace**, a **RAG + Gemini symptom assistant**, a **Multimodal Gemini Vision Lab Report OCR analyzer**, an **8-class Random Forest clinical risk engine with SHAP Explainable AI**, **Fernet-encrypted SQLite persistence**, and a **2,000-record specialist doctor directory**.

---

## Key Features (v2.0)

- **3-Column Clinical Smart Workspace (`/`)**: Opens directly in Guest Demo mode (or auto-loads patient vitals/history when logged in), featuring:
  - **MediAI Smart Assistant (`/api/chat`)**: RAG-grounded clinical evaluation cards, extracted symptom chips, urgency badges, follow-up questions, prescription review modal, and medical disclaimers.
  - **Vital Monitoring & Analytics**: Animated SVG ECG waveform and color-coded Heart Rate, Blood Pressure, and Glucose indicators.
  - **AI Diagnostic Insights + SHAP Key Risk Drivers**: Interactive SVG node network (`Symptom Pattern → Clinical Context → Risk Assessment`) paired with live top-4 SHAP feature contributions.
  - **Smart Health Summary**: Live SpO2, BP, and ML Risk Score tiles with quick modal risk screening.
- **SHAP Explainable AI (`ml/explainer.py`)**: Persistent `shap.TreeExplainer` initialized at startup explains every 13-factor Random Forest prediction (`Healthy`, `Asthma`, `Diabetes`, `HeartDisease`, `Hypertension`, `KidneyDisease`, `LiverDisease`, `StrokeRisk`) with the top 4 contributing features (`increases_risk` vs `decreases_risk`).
- **Lab Report Vision Analyzer (`POST /api/analyze_report`)**: Drag-and-drop PNG, JPG, WEBP, or PDF lab reports (up to 5 MB, processed strictly in memory). Gemini Vision extracts vitals/labs to auto-fill assessment forms and highlights out-of-range abnormal markers in plain language.
- **HIPAA-Inspired Security & Privacy Hardening**:
  - **Fernet Field-Level PII Encryption (`database/crypto.py`)**: Encrypts `patients.contact` and `patients.medical_history` at rest using `MEDIAI_ENCRYPTION_KEY`.
  - **Immutable Security Audit Logging (`audit_logs`)**: Tracks login success/failure, patient registrations, admin record access, and lab report uploads with IP addresses and timestamps.
  - **Rate Limiting & Security Headers (`Flask-Limiter`)**: Protects `/api/chat` (`20/min`), `/api/analyze_report` (`10/min`), `/api/predict` (`30/min`), and `/login` (`10/min`) with JSON `429` responses and `X-Content-Type-Options`, `X-Frame-Options`, and `Referrer-Policy` headers.
- **SQLite Relational Database (`database/mediai.db`)**: `users`, `patients`, `predictions`, and `audit_logs` tables with foreign-key cascade, hashed admin credentials (`werkzeug.security`), `MEDIAI_DB_PATH` support, and idempotent CSV migration.
- **Specialist Finder & Printable Reports (`/find_doctor`, `/generate_report`)**: Searches 2,000+ doctor records sorted by rating, supports consultation slot booking, and generates print-ready clinical summaries.

---

## Quick Start

### 1. Install Dependencies

```bash
cd project
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

Generate a Fernet encryption key and configure `.env`:

```bash
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

```ini
SECRET_KEY=your-long-random-secret-key
MEDIAI_ENCRYPTION_KEY=your-44-char-fernet-key
GEMINI_API_KEY=your-google-gemini-api-key
GEMINI_MODEL=gemini-2.5-flash
```

> **Note:** Without `GEMINI_API_KEY`, symptom triage continues running via local clinical guidelines (`data/medical_guidelines.json`), while Vision lab OCR returns a graceful `503` prompt for manual entry.

### 3. Run Automated Tests (`pytest`)

The test suite runs against an isolated temporary SQLite database (`MEDIAI_DB_PATH`) so local data is never modified:

```bash
pytest -v
```

### 4. Run the Application

```bash
python app.py
```

Or on Windows PowerShell:

```powershell
.\run_app.ps1
```

Open **`http://127.0.0.1:5000/`**.

### Cloud Deployment (Render Blueprint)

`render.yaml` and `Procfile` configure a Gunicorn Python web service with model & SHAP preloading:

```text
web: gunicorn app:app --workers 2 --threads 4 --preload --timeout 60
```

Health check endpoint: `GET /health` → `{"status": "ok", "model_loaded": true}`

---

## Demo Credentials

- **Guest Demo Mode:** Immediate workspace access at `/`
- **Admin Portal (`/login`):** Username `admin` / Password `admin123`
- **Sample Patient (`/login`):** Patient ID `1690` / Mobile `9063390777`
