# MediAI — AI-Powered Healthcare & Clinical Prediction Platform

**MediAI** is an end-to-end, full-stack healthcare intelligence and machine learning web application built with **Python, Flask, and Scikit-learn**. It combines clinical risk prediction across multiple health parameters, interactive patient and admin analytics dashboards, and structured health insights in a single production-deployed web service.

---

## Key Features

- **Real-Time Clinical Risk Prediction:** Evaluates 13+ clinical and physiological parameters using trained **Random Forest** and ensemble machine learning models (`Scikit-learn`) to generate instant, structured health assessments.
- **Dual Interactive Dashboards:**
  - **Patient View:** Clean symptom/parameter input interface with clear risk breakdowns, visual indicators, and preventive health guidance.
  - **Admin & Analytics View:** Interactive trend visualization and historical prediction analytics powered by **Plotly** and **Jinja2**.
- **End-to-End ML Pipeline:** Automated synthetic/clinical dataset generation (`generate_comprehensive_data.py`), preprocessing (`Pandas`, `NumPy`), model training & serialization (`train_models.py`), and production inference (`app.py`).
- **Production-Ready Deployment:** Configured with **Gunicorn** (`Procfile`) and pinned runtime dependencies (`requirements.txt`, `runtime.txt`) for reliable cloud hosting.

---

## Tech Stack

- **Backend & Server:** Python, Flask, Gunicorn, REST APIs
- **Machine Learning & Data:** Scikit-learn, Pandas, NumPy, Joblib
- **Frontend & Visualization:** HTML5, CSS3, Jinja2 Templates, Plotly
- **Tools & Deployment:** Git, GitHub, Render / Cloud Hosting

---

## Project Architecture

```text
MediAI/
├── app.py                          # Main Flask application & inference routes
├── train_models.py                 # ML model training, evaluation & serialization pipeline
├── generate_comprehensive_data.py  # Clinical dataset generation & preprocessing utilities
├── utils.py                        # Helper functions, validation & feature encoding
├── templates/                      # Jinja2 HTML templates (Patient & Admin dashboards)
├── static/css/                     # Custom stylesheets & responsive UI assets
├── models/                         # Serialized ML model artifacts (gitignored)
├── datasets/                       # Processed training/testing datasets (gitignored)
├── requirements.txt                # Python dependencies
├── Procfile                        # Gunicorn production server entrypoint
└── runtime.txt                     # Python runtime version specification
