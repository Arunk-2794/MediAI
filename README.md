# MediAI — Bilingual Clinical Triage, Explainable AI & Health Interoperability Platform

**Live Demo:** https://mediai6.onrender.com/  
*(Hosted on Render free tier — the first load after inactivity typically takes ~30–60 seconds to wake up.)*

![Python 3.12.5](https://img.shields.io/badge/Python-3.12.5-0f766e)
![Flask](https://img.shields.io/badge/Flask-3.x-1f2937)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4.x-f97316)
![SHAP](https://img.shields.io/badge/Explainable_AI-SHAP-2563eb)
![Tests](https://img.shields.io/badge/Pytest-12%2F12%20Passing-16a34a)

MediAI is a full-stack clinical decision-support and patient health companion built for everyday accessibility (English & Telugu) and modern healthcare engineering standards—combining a Random Forest + SHAP risk engine, multimodal Gemini Vision/Audio pipelines, a multi-agent tool orchestrator, a confidence-gated physician review queue, HIPAA-inspired encryption, and HL7 FHIR R4 exports.

---

## Verified Architecture Snapshot

| Area | Details |
| :--- | :--- |
| **Backend & Views** | 26 Flask routes & REST endpoints, 10 Jinja2 templates |
| **ML & Explainability** | 8-class Random Forest (`models/unified_*.pkl`) + lazy-loaded SHAP `TreeExplainer` (top 4 risk drivers, ~40.7 ms attribution) |
| **Database** | SQLite with 6 tables (`users`, `patients`, `predictions`, `audit_logs`, `care_plans`, `clinical_reviews`) |
| **Interoperability** | HL7 FHIR R4 `Bundle` export with 5 LOINC-coded vitals (`8480-6`, `8462-4`, `1558-6`, `2093-3`, `39156-5`) |
| **Automated Testing** | 12 / 12 passing `pytest` tests on an isolated temporary SQLite DB (`MEDIAI_DB_PATH`) |
| **Deployment** | Gunicorn (`--workers 1 --threads 4 --preload --timeout 120`) on Render with Python `3.12.5` (`.python-version`) |

---

## Screenshots

| Home Workspace (English / తెలుగు) | 3-Step Health Checkup & Auto-BMI |
| :---: | :---: |
| ![MediAI Home Workspace](assets/screenshots/MEDIAI1.jpg) | ![MediAI 3-Step Checkup](assets/screenshots/MEDIAI2.jpg) |

| Specialist Finder & Booking |
| :---: |
| ![MediAI Specialist Finder](assets/screenshots/MEDIAI3.jpg) |

---

## Key Capabilities

- **Accessible Bilingual UI (`English | తెలుగు`)**
  - Warm high-contrast palette (`#f7f8f6` canvas + `#0f766e` deep teal), `17px` body typography with `Noto Sans Telugu`, 4 welcoming home action cards, 6 **Tap-to-Ask Symptom Cards**, and an `en-IN` / `te-IN` **Voice Mic** (Web Speech API).
- **Autonomous Clinical Agent Orchestrator (`ml/clinical_agent.py`, `POST /api/agent/consult`)**
  - `ClinicalOrchestrator` coordinates 4 tools—ML + SHAP risk assessment, medication safety check, specialist doctor matching, and SBAR brief drafting—via Gemini function calling with a deterministic offline fallback, rendered as a collapsible **AI Agent Reasoning Steps** timeline.
- **Confidence-Gated HITL Physician Review Queue (`GET /review_queue`, `POST /api/review_queue/<id>/resolve`)**
  - Flags predictions below `0.70` confidence or critical vital/symptom conflicts with `"Healthy"` into `clinical_reviews`, surfacing **Queued for Doctor Verification** badges and clinician **Approve / Override** actions in `/dashboard`.
- **Ambient Voice-to-SBAR Audio Pipeline (`POST /api/voice_consult`)**
  - Record up to 60 seconds of Telugu or English speech in the browser (`MediaRecorder`), transcribe via Gemini Multimodal Audio (`process_ambient_voice_consult`), automatically run 108 emergency checks, and populate symptoms, spoken vitals, and mentioned tablets directly into `/doctor_brief` SBAR.
- **HL7 FHIR R4 Interoperability Export (`ml/fhir_exporter.py`, `GET /api/export/fhir/<patient_id>`)**
  - Downloads compliant `application/fhir+json` `Bundle` exports containing `Patient`, LOINC-coded vitals `Observation` resources (`8480-6`, `8462-4`, `1558-6`, `2093-3`, `39156-5`), ML `Condition`, and `MedicationStatement` entries from `/patient_dashboard`.
- **Structured 3-Turn Doctor Triage & 108 Emergency Guard (`/api/chat`)**
  - Deterministic pre-LLM red-flag detector catches critical combinations (chest pain + sweating/shortness of breath/arm pain, `BP >= 180/120`, `glucose >= 300` or `< 55`, stroke warning signs, coughing blood) and triggers a red **Call 108 Emergency** banner in English or Telugu.
  - Guides non-emergency users through a 3-turn doctor follow-up flow (onset/duration → severity/associated conditions → structured clinical impression) with elder-friendly **Quick-Reply Chips**.
- **Prescription & Medicine Safety Scanner (`/api/scan_medicine`)**
  - Upload or photograph a medicine strip/prescription (`PNG`, `JPG`, `WEBP`, `PDF`, max 5 MB in memory) to view plain-language purpose, **Before/After Food** timing, side effects, and automatic safety alerts cross-checked against the user's health profile (e.g., NSAIDs + `KidneyDisease`, Metformin + `KidneyDisease`, Statins/Paracetamol + `LiverDisease`).
- **Longitudinal Health Twin & 7-Day Care Plan (`/patient_dashboard`, `/api/care_plan/*`)**
  - Automatically analyzes the last 2–5 stored screenings (`analyze_patient_trends`) to surface rising or improving Fasting Sugar, BP, and BMI alerts.
  - Generates a practical **7-Day South Indian / Indian Diet & Lifestyle Care Plan** tailored to the prediction and top SHAP risk drivers, complete with persistent Day 1–7 completion checkboxes.
- **One-Click SBAR Doctor Visit Brief (`/doctor_brief`, `/generate_report`)**
  - Synthesizes **S (Situation)**, **B (Background)**, **A (Assessment)**, and **R (Recommendation & 3 Tailored Questions for Your Doctor)** into a crisp, print-ready 1-page PDF clinical handoff sheet with Reference ID badge, vitals strip, SHAP bars, scanned medicines, and abnormal lab markers.
- **3-Step Health Checkup Wizard + SHAP XAI + Lab Report Vision OCR (`/predict`, `/result`, `/api/predict`, `/api/analyze_report`)**
  - Progressive 3-step form with live **Height (cm) & Weight (kg) Auto-BMI Calculator**, visual habit icon cards, Gemini Vision auto-fill from lab PDFs/photos, **Traffic-Light (Green / Yellow / Red)** result banner, and top-4 SHAP **Why This Result?** explanations.
- **HIPAA-Inspired Security & SQLite Persistence (`database/mediai.db`)**
  - **Fernet PII Encryption** (`database/crypto.py`) for `patients.contact` and `patients.medical_history`.
  - **Immutable Security Audit Log** (`audit_logs`) tracking logins, registrations, record views, lab uploads, medicine scans, voice consults, SBAR briefs, HITL resolutions, and FHIR exports.
  - **Rate Limiting & Security Headers** (`Flask-Limiter` + `X-
