# MediAI v4.0 — Autonomous Clinical Agent, HITL Review Queue & XAI Platform

**Live Demo:** [https://mediai6.onrender.com/](https://mediai6.onrender.com/)

> **Medical Disclaimer (Educational Prototype):** MediAI is an engineering portfolio & educational clinical decision-support prototype. It does **not** diagnose, treat, cure, or prevent any medical condition and does not replace a licensed physician or emergency medical services (`108` / `911`).

MediAI is a full-stack bilingual (**English | తెలుగు**) clinical decision-support platform built for everyday Indian users, families, and elders—combining an **8-class 13-feature Random Forest + SHAP XAI engine**, an **Autonomous Multi-Tool Clinical Agent (`ClinicalOrchestrator`)**, a **Confidence-Gated Human-in-the-Loop (HITL) Physician Review Queue**, **Multimodal Gemini Vision & Audio Pipelines**, a **Longitudinal Health Twin with 7-day Indian care plans**, **1-page printable SBAR Doctor Visit Briefs**, and **HL7 FHIR R4 interoperability export**.

---

## Demo Login & Quick Reviewer Walkthrough

No signup is required to explore the core AI workspace (`/`). To inspect longitudinal patient charts or clinician verification queues:

- **Guest Workspace:** Open `/` (or `https://mediai6.onrender.com/`) directly without login
- **Admin / Clinician Verification Portal (`/login` → Admin):** Username `admin` · Password `admin123` *(inspect Patient Directory & Physician Verification Queue on `/dashboard`)*
- **Sample Patient Portal (`/login` → Patient):** Patient ID `1690` · Mobile `9063390777` *(Account: Santosh — pre-seeded with longitudinal trend history & 7-day Care Plan)*

---

## v4.0 Architecture & Verified Metrics

- **Web & API Surface (`26` Flask Routes):** `app.py` serves Server-Rendered Jinja2 templates + REST endpoints (`/api/chat`, `/api/predict`, `/api/analyze_report`, `/api/scan_medicine`, `/api/voice_consult`, `/api/agent/consult`, `/api/care_plan/*`, `/review_queue`, `/api/export/fhir/<patient_id>`, `/health`).
- **ML & Explainability (`40.7 ms` Inference + SHAP):** Preloaded 13-feature `RandomForestClassifier` + `StandardScaler` + `LabelEncoder`s + `shap.TreeExplainer` computing top 4 clinical risk drivers per prediction.
- **Relational SQLite & Security (`6` Tables):** `users`, `patients`, `predictions`, `audit_logs`, `care_plans`, and `clinical_reviews` with `PRAGMA foreign_keys = ON`, parameterized `?` queries, Fernet PII encryption (`patients.contact`, `patients.medical_history`), immutable security audit logs, security headers, and `Flask-Limiter` rate controls.
- **Automated Verification (`12 / 12` Passing Tests):** `tests/test_mediai.py` verifies health checks, SHAP XAI, Fernet ciphertext at rest, Vision OCR, medicine interaction warnings, longitudinal trend alerts, SBAR brief rendering, HITL review resolution, multi-tool agent orchestration, audio SBAR extraction, and LOINC-coded HL7 FHIR R4 Bundles against an isolated temporary SQLite DB (`MEDIAI_DB_PATH`).

---

## Key Capabilities (v4.0)

- **Autonomous Clinical Agent Orchestrator (`ml/clinical_agent.py`, `POST /api/agent/consult`)**:
  - Multi-step Supervisor Agent (`ClinicalOrchestrator`) using Gemini function/tool calling (with deterministic multi-step fallback offline) across 4 clinical tools: `tool_run_ml_risk_assessment`, `tool_check_medication_safety`, `tool_match_specialist_doctor`, and `tool_draft_sbar_brief`.
  - Renders a collapsible **AI Agent Reasoning Steps** timeline showing each invoked tool (`ML + SHAP` → `Safety Check` → `Specialist Match` → `SBAR Draft`) and its clinical outcome.
- **Confidence-Gated HITL Physician Verification Queue (`clinical_reviews`, `/dashboard`, `/review_queue`)**:
  - `evaluate_clinical_confidence()` flags any screening with model probability `< 70%` or critical vitals/symptoms conflicting with a `"Healthy"` prediction, tagging results as **Queued for Doctor Verification** and logging the case with an SBAR snapshot.
  - Admin clinicians review pending cases directly inside the **Physician Verification Queue** on `/dashboard` (`POST /api/review_queue/<id>/resolve` to `APPROVED` or `OVERRIDDEN`).
- **Ambient Voice-to-SBAR Multimodal Audio Consult (`/api/voice_consult`)**:
  - Record up to 60 seconds of Telugu or English speech in the browser (`MediaRecorder`), transcribe via Gemini Multimodal Audio (`process_ambient_voice_consult`), automatically run 108 emergency checks, and populate symptoms, spoken vitals, and mentioned tablets directly into `/doctor_brief` SBAR.
- **HL7 FHIR R4 Interoperability Export (`ml/fhir_exporter.py`, `GET /api/export/fhir/<patient_id>`)**:
  - Downloads compliant `application/fhir+json` `Bundle` exports containing `Patient`, LOINC-coded vitals `Observation` resources (`8480-6`, `8462-4`, `1558-6`, `2093-3`, `39156-5`), ML `Condition`, and `MedicationStatement` entries from `/patient_dashboard` and `/doctor_brief`.

- **Accessible Bilingual UI (`English | తెలుగు`)**: Warm high-contrast palette (`#f7f8f6` canvas + `#0f766e` deep teal), `17px` body typography with `Noto Sans Telugu`, 4 welcoming home action cards, 6 **Tap-to-Ask Symptom Cards**, and an `en-IN` / `te-IN` **Voice Mic** (Web Speech API).
- **Module 1 — Structured 3-Turn Doctor Triage & 108 Emergency Guard (`/api/chat`)**:
  - Deterministic pre-LLM red-flag detector catches critical combinations (chest pain + sweating/shortness of breath/arm pain, `BP >= 180/120`, `glucose >= 300` or `< 55`, stroke warning signs, coughing blood) and triggers a red **Call 108 Emergency** banner in English or Telugu.
  - Guides non-emergency users through a 3-turn doctor follow-up flow (onset/duration → severity/associated conditions → structured clinical impression) with elder-friendly **Quick-Reply Chips**.
- **Module 2 — Prescription & Medicine Safety Scanner (`/api/scan_medicine`)**:
  - Upload or photograph a medicine strip/prescription (`PNG`, `JPG`, `WEBP`, `PDF`, max 5 MB in memory) to view plain-language purpose, **Before/After Food** timing, side effects, and automatic safety alerts cross-checked against the user's health profile (e.g., NSAIDs + `KidneyDisease`, Metformin + `KidneyDisease`, Statins/Paracetamol + `LiverDisease`).
- **Module 3 — Longitudinal Health Twin & 7-Day Care Plan (`/patient_dashboard`, `/api/care_plan/*`)**:
  - Automatically analyzes the last 2–5 stored screenings (`analyze_patient_trends`) to surface rising or improving Fasting Sugar, BP, and BMI alerts.
  - Generates a practical **7-Day South Indian / Indian Diet & Lifestyle Care Plan** tailored to the prediction and top SHAP risk drivers, complete with persistent Day 1–7 completion checkboxes.
- **Module 4 — One-Click SBAR Doctor Visit Brief (`/doctor_brief`, `/generate_report`)**:
  - Synthesizes **S (Situation)**, **B (Background)**, **A (Assessment)**, and **R (Recommendation & 3 Tailored Questions for Your Doctor)** into a crisp, print-ready 1-page PDF clinical handoff sheet with Reference ID badge, vitals strip, SHAP bars, scanned medicines, and abnormal lab markers.
- **3-Step Health Checkup Wizard + SHAP XAI + Lab Report Vision OCR (`/predict`, `/result`, `/api/predict`, `/api/analyze_report`)**:
  - Progressive 3-step form with live **Height (cm) & Weight (kg) Auto-BMI Calculator**, visual habit icon cards, Gemini Vision auto-fill from lab PDFs/photos, **Traffic-Light (Green / Yellow / Red)** result banner, and top-4 SHAP **Why This Result?** explanations.
- **HIPAA-Inspired Security & SQLite Persistence (`database/mediai.db`)**:
  - **Fernet PII Encryption** (`database/crypto.py`) for `patients.contact` and `patients.medical_history`.
  - **Immutable Security Audit Log** (`audit_logs`) tracking logins, registrations, record views, lab uploads, medicine scans, and SBAR brief generation.
  - **Rate Limiting & Security Headers** (`Flask-Limiter` + `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).

---

## Quick Start

```bash
cd project
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
cp .env.example .env
```

Set `.env` keys:

```ini
SECRET_KEY=your-long-random-secret-key
MEDIAI_ENCRYPTION_KEY=your-44-char-fernet-key
GEMINI_API_KEY=your-google-gemini-api-key
GEMINI_MODEL=gemini-2.5-flash
MEDIAI_DB_PATH=database/mediai.db
```

Run automated tests (`pytest -v`, isolated temporary SQLite DB):

```bash
pytest -v
```

Launch locally:

```bash
python app.py
# Open http://127.0.0.1:5000/
```
