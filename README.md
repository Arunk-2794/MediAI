# MediAI — Clinical Smart Assistant & ML Risk Assessment Platform

MediAI is a full-stack clinical decision-support web application that combines a **3-column real-time AI workspace**, a **RAG + Gemini symptom triage assistant**, an **8-class Random Forest clinical risk engine**, **SQLite persistence**, and a **2,000-record specialist doctor directory**.

---

## Key Features

- **Immediate 3-Column Clinical Workspace (`/`)**: Opens directly into the active diagnostic dashboard in Guest Demo mode (or auto-loads vitals and history when signed in as a patient), featuring:
  - **MediAI Smart Assistant**: Interactive symptom triage chat with extracted symptom chips, urgency badges, clinical follow-up questions, prescription review modal, and medical disclaimers.
  - **Vital Monitoring & Analytics**: Animated SVG ECG waveform and color-coded BPM, Blood Pressure, and Fasting Glucose indicators.
  - **AI Diagnostic Insights**: Interactive SVG node network (`Symptom Pattern → Clinical Context → Risk Assessment`) with dynamic confidence weights.
  - **Smart Health Summary**: Live SpO2, BP, and 13-factor ML Risk Score tiles.
- **8-Class Random Forest Clinical Engine (`/api/predict`, `/predict`, `/result`)**: Evaluates 13 demographic, vital, lab, and lifestyle parameters (`Age`, `Gender`, `BMI`, `BP_Sys`, `BP_Dia`, `Glucose`, `Cholesterol`, `Smoking`, `Alcohol`, `Activity`, `Diet`, `Sleep`, `FamilyHistory`) across 8 clinical classes (`Healthy`, `Asthma`, `Diabetes`, `HeartDisease`, `Hypertension`, `KidneyDisease`, `LiverDisease`, `StrokeRisk`) with a Chart.js probability breakdown.
- **RAG + Gemini Healthcare Assistant (`llm_assistant.py`)**: Retrieves verified symptom clusters, red-flag alerts, and preventive guidance from `data/medical_guidelines.json`, invokes Gemini (`google-genai`) with strict JSON schema validation, and seamlessly falls back to local guideline-based triage if `GEMINI_API_KEY` is unset or rate-limited.
- **SQLite Relational Persistence (`database/mediai.db`)**: Stores hashed admin credentials (`users`), patient profiles (`patients`), and longitudinal risk screenings (`predictions` with foreign-key cascade and indexed lookups), with idempotent auto-migration from legacy CSV seed files on startup.
- **Specialist Consultation Finder (`/find_doctor`)**: Searches 2,000+ doctor records in `datasets/doctor_dataset.csv`, auto-preselects the AI/ML-recommended specialist, ranks results by rating and experience, and supports consultation slot booking and printable clinical reports (`/generate_report`).

---

## Tech Stack

- **Backend:** Python 3.12, Flask 3.0, Gunicorn, Werkzeug Security
- **Machine Learning:** Scikit-learn 1.4 (`RandomForestClassifier`, `StandardScaler`, `LabelEncoder`), Pandas, NumPy, Joblib
- **AI / LLM:** Google GenAI SDK (`google-genai`) + JSON clinical RAG guidelines
- **Database:** SQLite3 (`database/schema.sql`, `database/db.py`)
- **Frontend:** Jinja2 Templates, Custom Clinical CSS (`mediai.css`), Vanilla JS (`assistant.js`), Chart.js, SVG Telemetry

---

## Quick Start

### 1. Clone & Install Dependencies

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

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```ini
SECRET_KEY=your-long-random-secret-key
GEMINI_API_KEY=your-google-gemini-api-key
GEMINI_MODEL=gemini-2.5-flash
```

> **Note:** If `GEMINI_API_KEY` is omitted, MediAI automatically runs in resilient local RAG guideline-triage mode so all chat workflows remain functional.

### 3. Train Model Artifacts (Optional — Pre-trained `.pkl` Included)

```bash
python generate_comprehensive_data.py
python train_models.py
```

### 4. Run the Application

```bash
python app.py
```

Or on Windows PowerShell using the setup launcher:

```powershell
.\run_app.ps1
```

Open **`http://127.0.0.1:5000/`** in your browser.

### Production Deployment (Render / Gunicorn)

`Procfile` is configured to preload the ML model and initialize SQLite once in the master process:

```text
web: gunicorn app:app --workers 2 --threads 4 --preload --timeout 60
```

Health check endpoint: `GET /health` → `{"status": "ok", "model_loaded": true}`

---

## Demo Credentials

- **Guest Demo Mode:** Immediate access at `/` without login
- **Admin Portal (`/login`):** Username `admin` / Password `admin123`
- **Sample Patient (`/login`):** Patient ID `1690` / Mobile `9063390777`
