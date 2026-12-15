import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "datasets", "disease_dataset.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODELS_DIR, exist_ok=True)


def train_unified_model():
    print("Training Unified Disease Model...")
    try:
        # Preserve literal "None" strings instead of parsing them as NaN
        df = pd.read_csv(DATASET_PATH, keep_default_na=False)
    except FileNotFoundError:
        print("Dataset not found. Please run generate_comprehensive_data.py first.")
        return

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
    X = df[feature_cols].copy()
    y = df["TargetLabel"]

    encoders = {}
    categorical_cols = [
        "Gender",
        "Smoking",
        "AlcoholIntake",
        "PhysicalActivity",
        "DietQuality",
        "FamilyHistory",
    ]

    for col in categorical_cols:
        X[col] = X[col].replace("", "None").fillna("None").astype(str)
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le
        print(f"Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    print(f"Unified Model Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")
    print("Classification Report:\n", classification_report(y_test, model.predict(X_test)))

    joblib.dump(model, os.path.join(MODELS_DIR, "unified_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "unified_scaler.pkl"))
    joblib.dump(encoders, os.path.join(MODELS_DIR, "unified_encoders.pkl"))
    print("Unified Model and Encoders Saved.\n")


if __name__ == "__main__":
    train_unified_model()
