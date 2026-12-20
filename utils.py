import os

import pandas as pd

from database.db import (
    analyze_patient_trends,
    fetch_all_patients,
    fetch_clinical_reviews,
    fetch_patient_by_id,
    fetch_patient_predictions,
    get_latest_care_plan,
    insert_clinical_review,
    insert_patient,
    insert_prediction,
    resolve_clinical_review,
    save_care_plan,
    toggle_care_plan_day,
    verify_patient,
    verify_user,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCTOR_FILE = os.path.join(BASE_DIR, "datasets", "doctor_dataset.csv")

PATIENT_COLUMNS = [
    "Patient ID",
    "Name",
    "Age",
    "Gender",
    "Blood Group",
    "Contact",
    "City/Village",
    "Medical History",
]


def login_user(username, password):
    """Authenticate an admin user against SQLite users table."""
    return verify_user(username, password)


def login_patient(identifier, contact):
    """Authenticate a patient using ID/Name and Contact Number via SQLite."""
    return verify_patient(identifier, contact)


def save_prediction(patient_id, disease, risk_score, inputs=None):
    """Save a prediction result to the SQLite predictions table."""
    insert_prediction(patient_id, disease, risk_score, inputs_json=inputs)
    return True


def get_patient_history(patient_id):
    """Retrieve prediction history for a specific patient from SQLite."""
    return fetch_patient_predictions(patient_id)


def get_patients():
    """Load all patients from SQLite as a DataFrame for route compatibility."""
    records = fetch_all_patients()
    if not records:
        return pd.DataFrame(columns=PATIENT_COLUMNS)
    return pd.DataFrame(records, columns=PATIENT_COLUMNS)


def add_patient(patient_data):
    """Add a new patient record to SQLite."""
    return insert_patient(patient_data)


def get_patient_by_id(patient_id):
    """Retrieve patient details by ID from SQLite."""
    return fetch_patient_by_id(patient_id)


def get_doctor_search_options():
    """Get unique cities and specializations for the dropdowns."""
    if not os.path.exists(DOCTOR_FILE):
        return [], []

    try:
        df = pd.read_csv(DOCTOR_FILE, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(DOCTOR_FILE, encoding="latin1")

    cities = sorted(df["Hospital Location"].dropna().unique().tolist())
    specializations = sorted(df["Doctor Specialization"].dropna().unique().tolist())
    return cities, specializations


def search_doctors(city=None, specialization=None):
    """Search doctors by city and specialization."""
    if not os.path.exists(DOCTOR_FILE):
        return []

    try:
        df = pd.read_csv(DOCTOR_FILE, encoding="utf-8")
    except UnicodeDecodeError:
        df = pd.read_csv(DOCTOR_FILE, encoding="latin1")

    if city and city != "Select City":
        df = df[df["Hospital Location"] == city]

    if specialization and specialization != "Select Specialization":
        df = df[df["Doctor Specialization"] == specialization]

    return df.to_dict("records")
